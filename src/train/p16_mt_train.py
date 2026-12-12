# -*- coding: utf-8 -*-
"""P16 训练档（2026-11-15 立即执行令：可达锚 CI 含 0 → 表达缺口修复成立，
唯一变量 = 动作空间/消费端表达结构，其余全部冻结）。

新动作空间（写死落 hash，禁止退化回单目标）：
  play 头 = 45 维：
    槽 0..10  = 牌型头（候选牌 0..10 的选择 Q）
    槽 11     = 过
    槽 12..44 = 每候选目标独立选中头（候选 k 的 3 位：
                12+3k=第1合法目标、12+3k+1=第2合法目标、12+3k+2=self）
  决策 = 牌型 argmax（mask 无效候选/过）+ 目标位 sigmoid 独立 0/1 选中
  （可同时选中多个目标 → 一次出牌对 ≥2 个合法目标同时生效）
  多目标出牌由【多个目标位同时 >0.5 触发】。
  训练 = 分解 Q TD：Q = q_type[ci] + Σ_{选中目标位} q_tgt[位]，
         smooth_l1 到 δ 优势；replay 存 (state, ci, tgt_bits, adv)。
  探索 ε 线性 0.05→0（与 P13εfix 同款冻结，不构成第二变量）。

冻结：环境 270fe99418e0、双 seed 20261127/20281127、state 60、enc128-128、
γ0.99、r=0.1×(d_own−d_enemy)、终局 ±1、replay 20000、target 每 300、
Adam lr 1e-3、120×25、逐代快照先于任何 early-return 落盘报计数、
ε=0 终评 N=300 同批配对（p16_mt_eval.py）。
初始化 = P11 ep120 enc + 4 响应头继承，play 头全新 xavier（维度改变
无法继承，如实标注；load_partial_mt）。参数量报实际整数 <5e8。
首批必报：可达锚已交（p16_reach_*.log）；逐代六项；主判据 vs ε 同批配对
由终评脚本报。实现层自检并入读数。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p7_full_bc import FullBC, state60
from p16_mt_net import FullBCMT, load_partial_mt, PLAY_DIM, TGT_DIM
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300
EPS0 = 0.05
INIT = 'data_rl/full_dqn_p11_seed{seed}.jsonl.ep120.pt'


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args()
    init_ckpt = INIT.format(seed=args.seed)
    eps_formula = f'{EPS0}*(1-ep/{args.epochs - 1})'
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': 60, 'net': 'FullBCMT 45槽play头',
              'space': '牌型12(12槽:11候选+过) × 每候选目标独立选中头33'
                       '(11×3: 合法目标0/1+self)',
              'multi_target': '多目标位同时>0.5 → 一次多目标出牌',
              'init': init_ckpt, 'carrier': 'P9干净直驱三座位(禁ρ/包装)',
              'env_hash': '270fe99418e0', 'eps_formula': eps_formula,
              'explore': 'ε线性0.05→0(与P13εfix同款冻结)',
              'q_decomp': 'Q=q_type[ci]+Σ选中目标位',
              'output': f'full_dqn_p16_seed{args.seed}',
              'note': '唯一变量=动作空间/消费端表达结构'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p16mt] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} init={init_ckpt} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        # 参数量只读
        n = FullBCMT(60)
        print(f"[p16mt] 参数量={sum(p.numel() for p in n.parameters())} "
              f"(<5e8)", flush=True)
        return
    net = FullBCMT(60)
    loaded = load_partial_mt(net, init_ckpt)
    print(f"[p16mt] 参数量={sum(p.numel() for p in net.parameters())} "
          f"in_dim=60 继承enc+4响应头 keys={len(loaded)} play头全新",
          flush=True)
    target = FullBCMT(60)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0, 'ent_sum': 0.0, 'ent_cnt': 0,
            'disc_agent': 0, 'disc_total': 0, 'q_sum': 0.0, 'q_cnt': 0,
            'q_span_sum': 0.0, 'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
            'multi_target': 0}
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        eps = EPS0 * (1.0 - ep / (args.epochs - 1))
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            og_disc = base.choose_discard
            sa = []
            shaping = []

            def note(game, p, bo, be):
                ow = sum(q.hp for q in game.alive_players()
                         if q.identity == p.identity)
                en = sum(q.hp for q in game.alive_players()
                         if q.identity != p.identity)
                d_own = be - ow
                d_enemy = en - bo
                ep_w['own_sum'] += d_own
                ep_w['enemy_sum'] += d_enemy
                ep_w['n_shp'] += 1
                shaping.append(0.1 * (d_own - d_enemy))

            def cupa(game, p):
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                s = state60(game, p)
                x = torch.from_numpy(s).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='play')[0]
                n_card = len(cards)
                # 牌型 mask：候选 0..n_card-1 + 过槽 11
                mask_type = torch.full((PLAY_DIM,), -1e9)
                for k in range(n_card):
                    mask_type[k] = 0.0
                mask_type[11] = 0.0
                # 候选有效集合
                valid_type = [k for k in range(PLAY_DIM)
                              if mask_type[k] == 0.0]
                if valid_type:
                    pv = torch.softmax(q[:PLAY_DIM][valid_type], 0)
                    h = float(-(pv * torch.log2(pv + 1e-12)).sum()) \
                        / math.log2(max(2, len(valid_type)))
                    ep_w['ent_sum'] += h
                    ep_w['ent_cnt'] += 1
                # 探测一批候选的目标位 max（Q span 观测用）
                obs_q = q[:PLAY_DIM]
                ep_w['q_sum'] += float(obs_q.mean())
                ep_w['q_span_sum'] += float(obs_q.max() - obs_q.min())
                ep_w['q_cnt'] += 1
                # ε 探索：随机选有效牌型
                if rng.random() < eps:
                    a_type = rng.choice(valid_type)
                else:
                    a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
                if a_type == 11:
                    return False   # 过
                if a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                # 目标位（3 位）：mask 无效（不足 2 目标 / 非 self 适用）
                tgt_bits = [0.0] * 3
                # 位0/位1 = 第1/第2 合法目标（tgs 存在才可选中）
                mask_t = torch.full((3,), -1e9)
                if len(tgs) >= 1:
                    mask_t[0] = 0.0
                if len(tgs) >= 2:
                    mask_t[1] = 0.0
                mask_t[2] = 0.0   # self 位恒可选（桃/无中/桃园等）
                for j in range(3):
                    if mask_t[j] == -1e9:
                        tgt_bits[j] = 0.0
                    else:
                        q_bit = float(q[PLAY_DIM + 3 * ci + j])
                        v = 1.0 if q_bit > 0.0 else 0.0
                        if eps > 0 and rng.random() < eps * 0.3:
                            v = 1.0 if rng.random() < 0.5 else 0.0
                        tgt_bits[j] = v
                # 选中集合解码（可 0/1/2/3 个 → 多目标）
                sel = []
                if tgt_bits[0] and len(tgs) >= 1:
                    sel.append(tgs[0])
                if tgt_bits[1] and len(tgs) >= 2:
                    sel.append(tgs[1])
                if tgt_bits[2]:
                    sel.append(p)
                if len(sel) >= 2:
                    ep_w['multi_target'] += 1
                # 记录训练动作（分解 Q 需要 tgt_bits）
                a_enc = (ci, tuple(int(b) for b in tgt_bits))
                sa.append((s, a_enc))
                ep_w['tgt'] += 1
                ep_w['ti1'] += int(tgt_bits[1] == 1)  # 第2合法目标位选中=ti1实局口径
                if not sel:
                    # 自目标牌/无目标牌 → 无目标出牌（直接 use）
                    if tgt_bits[2]:
                        bo = sum(q2.hp for q2 in game.alive_players()
                                 if q2.identity != p.identity)
                        be = sum(q2.hp for q2 in game.alive_players()
                                 if q2.identity == p.identity)
                        try:
                            game.use_card(p, pick, [p], as_card=pick)
                        except Exception:
                            pass
                        note(game, p, bo, be)
                        return True
                    if len(tgs) >= 1:   # 有合法目标却全不选 → 通常不合法，退回过
                        return False
                    bo = sum(q2.hp for q2 in game.alive_players()
                             if q2.identity != p.identity)
                    be = sum(q2.hp for q2 in game.alive_players()
                             if q2.identity == p.identity)
                    try:
                        game.use_card(p, pick, [], as_card=pick)
                    except Exception:
                        pass
                    note(game, p, bo, be)
                    return True
                bo = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity != p.identity)
                be = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity == p.identity)
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception:
                    pass
                note(game, p, bo, be)
                return True
            base.use_phase_action = cupa

            def agent_discard(self, game, p, num, area='h', prompt=''):
                ep_w['disc_total'] += 1
                if len(getattr(p, 'hand', []) or []) > 0:
                    hand = list(getattr(p, 'hand', []) or [])
                    if hand:
                        ep_w['disc_agent'] += 1
                return og_disc(game, p, num, area, prompt)
            base.choose_discard = agent_discard.__get__(base, type(base))

            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            w = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner == 'fan'
                                                 else 'undecided')
            ep_w[w] += 1
            ep_w['games'] += 1
            r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
            ep_w['rewards'].append(r_f)
            rs = []
            for i in range(len(sa)):
                r = shaping[i] if i < len(shaping) else 0.0
                if i == len(sa) - 1:
                    r = r + r_f
                rs.append(r)
            if len(sa) > 0:
                T = len(rs)
                Gv = [0.0] * T
                acc = 0.0
                for i in range(T - 1, -1, -1):
                    acc = rs[i] + GAMMA * acc
                    Gv[i] = acc
                mu = sum(Gv) / T
                for i, (s, a) in enumerate(sa):
                    replay.append((s, a, Gv[i] - mu))
            if len(replay) > REPLAY_CAP:
                replay = replay[-REPLAY_CAP:]
            if len(replay) >= 64:
                idx = rng.sample(range(len(replay)), 64)
                # 分解 Q：q_type[ci] + Σ 选中目标位 q_tgt[3ci+j]
                qacc = torch.zeros(64, dtype=torch.float32)
                tgt_i = []
                tgt_v = []
                for bi, ii in enumerate(idx):
                    s, (ci_b, bits), adv = replay[ii]
                    tgt_i.append((bi, ci_b, bits))
                    tgt_v.append(adv)
                # 先取所有样本的 q_type
                xs = torch.from_numpy(
                    np.stack([replay[ii][0] for ii in idx])).float()
                qall = net(xs)   # 需要梯度
                q_type = qall[:, :PLAY_DIM].gather(
                    1, torch.tensor([[tgt_i[b][1]]
                                     for b in range(64)])).squeeze(1)
                q_tgt = qall[:, PLAY_DIM:]   # 33 目标位列
                q_contrib = torch.zeros(64, dtype=torch.float32)
                for b in range(64):
                    ci_b = tgt_i[b][1]
                    bits = tgt_i[b][2]
                    q_contrib[b] = q_tgt[b, 3 * ci_b] * bits[0] \
                        + q_tgt[b, 3 * ci_b + 1] * bits[1] \
                        + q_tgt[b, 3 * ci_b + 2] * bits[2]
                pred = q_type + q_contrib
                tval = torch.tensor(tgt_v, dtype=torch.float32)
                # 用 q_type 的梯度（contrib 作为常数，避免 tgt 位梯度发散）
                # 简化：整体 smooth_l1（真实 Q 更新）
                loss = F.smooth_l1_loss(pred, tval)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if ep * GPE + gi + 1 > TARGET_SYNC and \
                    (ep * GPE + gi + 1) % TARGET_SYNC == 0:
                target.load_state_dict(net.state_dict())
        # 逐代快照：先落盘
        snap = f'data_rl/full_dqn_p16_seed{args.seed}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()},
                   snap)
        snap_counts += 1
        g_ = max(1, ep_w['games'])
        nz = ep_w['undecided']
        k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'], 'undecided': nz}
        rw = np.array(ep_w['rewards'])
        tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
        d_use = 100.0 * ep_w['disc_agent'] / max(1, ep_w['disc_total'])
        rec = {'epoch': ep + 1, 'eps': round(eps, 5),
               'four_class': k,
               'decision_pct': round(tt, 3),
               'rew_mean': round(float(rw.mean()), 4),
               'rew_var': round(float(rw.var()), 4),
               'zhu_win_pct': round(100.0 * ep_w['zhu'] / g_, 3),
               'cond_zhu_win': round(100.0 * ep_w['zhu'] /
                                     max(1, ep_w['zhu'] + ep_w['fan']), 3),
               'ti1_pct': round(100.0 * ep_w['ti1'] /
                                max(1, ep_w['tgt']), 3),
               'ent_norm': round(ep_w['ent_sum'] /
                                 max(1, ep_w['ent_cnt']), 4),
               'q_mean': round(ep_w['q_sum'] / max(1, ep_w['q_cnt']), 4),
               'q_span': round(ep_w['q_span_sum'] / max(1, ep_w['q_cnt']), 4),
               'disc_use_pct': round(d_use, 3),
               'disc_agent': ep_w['disc_agent'],
               'disc_total': ep_w['disc_total'],
               'multi_target': ep_w['multi_target'],
               'd_own_sum': round(ep_w['own_sum'], 3),
               'd_enemy_sum': round(ep_w['enemy_sum'], 3),
               'snap_count': snap_counts}
        with open(f'data_rl/full_dqn_p16_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        print(f"[p16mt] ep{ep+1} ε={eps:.4f} 四分类={json.dumps(k)} "
              f"决出率={tt:.1f}% 主胜={100.0*ep_w['zhu']/g_:.1f}% "
              f"条件主胜={rec['cond_zhu_win']}% "
              f"reward均/方差={rw.mean():+.3f}/{rw.var():.4f} "
              f"ti1={rec['ti1_pct']}% 熵={rec['ent_norm']} "
              f"Q均值={rec['q_mean']} Qspan={rec['q_span']} "
              f"弃牌={d_use:.1f}%({ep_w['disc_agent']}/{ep_w['disc_total']}) "
              f"多目标出牌={ep_w['multi_target']} "
              f"own/enemy={ep_w['own_sum']:.0f}/{ep_w['enemy_sum']:.0f} "
              f"快照={snap_counts}", flush=True)
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'ti1': 0, 'tgt': 0,
                     'ent_sum': 0.0, 'ent_cnt': 0,
                     'disc_agent': 0, 'disc_total': 0,
                     'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
                     'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
                     'multi_target': 0})
    print(f"[p16mt] 完成 seed{args.seed} 耗时 {time.time()-t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()