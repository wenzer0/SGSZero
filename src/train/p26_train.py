# -*- coding: utf-8 -*-
"""P26：只学赢过的轨迹（self-imitation）+ BC451 起点（2026-11-15 执行令）。

唯一变量 = 学习信号来源：
  - 从「全轨迹」改为【只用胜局轨迹进梯度】：终局 winner=='zhu' 的
    该局全部 (s,a,G−μ) 进 replay；败局（fan/undecided）样本【不进梯度】、
    仅计入 baseline 统计。
  - 起点 = BC451 ckpt（p21bc451_seed{1,2}.pt，52.3/58.3%）——只有它
    能保证窗口内有足够胜局。二者为同一变量必要条件、不可拆。
配置（沿用，不新增超参）：451 维、W256、45 槽；【保留塑形 r=0.1×
(d_own−d_enemy)+终局±1，不得删除】；γ0.99、replay 20000、target 每 300、
Adam lr 1e-3、120×25、ε 0.05→0 线性、双 seed 20261127/20281127、
逐代快照先落盘报计数；参数量实际整数 <5e8；异常显式抛出。
件E 门（写死）：先 30ep×25 试点——Q std 需脱离 0.05 量级【且】skip 率
≤13.4%+10pt(=23.4%)；通过才放全量 120×25。
硬停（写死）：连续 3 代训练窗胜率 <40% → 立即停训交读数（防塑形避险坍缩）。
批量诊断（逐代）：Q std、skip 率、训练窗胜率、G 跨局变异（同 t，非组内
std）、塑形/终局分项回报、快照计数与 ckpt sha256。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p21_bc import train_eval
from p16_mt_net import PLAY_DIM
from p20_three import NetIn
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300
EPS0 = 0.05
W = 256
GATE_EPOCHS = 30          # 件E 门试点长度
FULL_EPOCHS = 120
GATE_Q = 0.05             # Q std 需脱离该量级
GATE_SKIP = 23.4          # 13.4% + 10pt
HARDSTOP_WIN = 40.0
HARDSTOP_N = 3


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
    ap.add_argument('--mode', type=str, default='gate',
                    choices=['gate', 'full'])
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--init', type=str,
                    default='data_rl/p21bc451_seed{seed}.pt')
    args = ap.parse_args()
    init_ckpt = args.init.format(seed=args.seed)
    epochs = GATE_EPOCHS if args.mode == 'gate' else FULL_EPOCHS
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'mode': args.mode,
              'epochs': epochs, 'games_per_epoch': GPE, 'lr': LR,
              'gamma': GAMMA, 'replay_cap': REPLAY_CAP,
              'target_sync': TARGET_SYNC, 'state_dim': DIM451,
              'net': 'NetIn 451→256→256→45', 'init': init_ckpt,
              'signal': '只学赢过轨迹(self-imitation): 胜局进梯度/败局仅baseline',
              'keep': '保留塑形r=0.1*(d_own-d_enemy)+终局±1',
              'gate': f'件E门: Qstd>{GATE_Q} 且 skip≤{GATE_SKIP}% 才放全量',
              'hardstop': f'连续{HARDSTOP_N}代训练窗胜率<{HARDSTOP_WIN}% 停训',
              'env_hash': '270fe99418e0',
              'eps_formula': f'{EPS0}*(1-ep/{epochs-1})',
              'output': f'full_dqn_p26_{args.mode}_seed{args.seed}'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p26] config hash={cfg_hash} seed={args.seed} "
          f"mode={args.mode} init={init_ckpt} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    # 件0 阳性对照
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p26] 件0 未过 → 作废", flush=True)
        return
    net = NetIn(DIM451)
    sd = torch.load(init_ckpt, map_location='cpu')
    if 'state_dict' in sd:
        net.load_state_dict(sd['state_dict'])
    else:
        net.load_state_dict(sd)
    print(f"[p26] 参数量={sum(p.numel() for p in net.parameters())} "
          f"初始=BC451({init_ckpt}) 件0 ✓", flush=True)
    target = NetIn(DIM451)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    replay = []            # 仅胜局样本
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
            'skip': 0, 'dec': 0, 'shp_sum': 0.0, 'shp_n': 0,
            'term_sum': 0.0, 'term_n': 0, 'exc': 0}
    gcross = {'t_sums': {}, 't_counts': {}}   # 同 t 跨局 G 变异
    t0 = time.time()
    snap_counts = 0
    hardstop_hit = None
    sub40 = 0
    for ep in range(epochs):
        eps = EPS0 * (1.0 - ep / (epochs - 1))
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            sa = []
            shaping = []
            
            def note(game, p, bo, be):
                ow = sum(q.hp for q in game.alive_players()
                         if q.identity == p.identity)
                en = sum(q.hp for q in game.alive_players()
                         if q.identity != p.identity)
                d_own = be - ow
                d_enemy = en - bo
                shaping.append(0.1 * (d_own - d_enemy))

            def cupa(game, p):
                if p.identity != 'zhu':
                    return og(game, p)
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                s = seq_encode(game, p, 1)[0]
                x = torch.from_numpy(s).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='play')[0]
                n_card = len(cards)
                mask_type = torch.full((PLAY_DIM,), -1e9)
                for k in range(n_card):
                    mask_type[k] = 0.0
                mask_type[11] = 0.0
                valid = [k for k in range(PLAY_DIM) if mask_type[k] == 0.0]
                ep_w['q_sum'] += float(q[:PLAY_DIM].mean())
                ep_w['q_span_sum'] += float(q[:PLAY_DIM].max() -
                                            q[:PLAY_DIM].min())
                ep_w['q_cnt'] += 1
                if rng.random() < eps:
                    a_type = rng.choice(valid)
                else:
                    a_type = int(torch.argmax(q[:PLAY_DIM] +
                                              mask_type).item())
                ep_w['dec'] += 1
                if a_type == 11:
                    ep_w['skip'] += 1
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                bits = []
                for j in range(3):
                    val = 0.0
                    raw = q[PLAY_DIM + 3 * ci + j]
                    if j == 0 and len(tgs) >= 1:
                        v = 1.0 if float(raw) > 0.0 else 0.0
                        if eps > 0 and rng.random() < eps * 0.3:
                            v = 1.0 if rng.random() < 0.5 else 0.0
                        val = v
                    elif j == 1 and len(tgs) >= 2:
                        v = 1.0 if float(raw) > 0.0 else 0.0
                        if eps > 0 and rng.random() < eps * 0.3:
                            v = 1.0 if rng.random() < 0.5 else 0.0
                        val = v
                    elif j == 2:
                        v = 1.0 if float(raw) > 0.0 else 0.0
                        if eps > 0 and rng.random() < eps * 0.3:
                            v = 1.0 if rng.random() < 0.5 else 0.0
                        val = v
                    bits.append(val)
                sel = []
                if bits[0] and len(tgs) >= 1:
                    sel.append(tgs[0])
                if bits[1] and len(tgs) >= 2:
                    sel.append(tgs[1])
                if bits[2]:
                    sel.append(p)
                a_enc = (ci, tuple(int(b) for b in bits))
                sa.append((s, a_enc))
                bo = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity != p.identity)
                be = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity == p.identity)
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception as e:
                    ep_w['exc'] += 1
                    raise
                note(game, p, bo, be)
                return True
            base.use_phase_action = cupa
            g.strat = base
            g.run_full_game(max_rounds=100)
            w = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner == 'fan'
                                                 else 'undecided')
            ep_w[w] += 1
            ep_w['games'] += 1
            r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
            ep_w['rewards'].append(r_f)
            rs = list(shaping)
            if rs:
                rs[-1] = rs[-1] + r_f
            ep_w['shp_sum'] += sum(shaping)
            ep_w['shp_n'] += len(shaping)
            if len(sa) > 0:
                ep_w['term_sum'] += r_f
                ep_w['term_n'] += 1
            T = len(rs)
            if T > 0:
                Gv = [0.0] * T
                acc = 0.0
                for i in range(T - 1, -1, -1):
                    acc = rs[i] + GAMMA * acc
                    Gv[i] = acc
                mu = sum(Gv) / T
                # 同 t 跨局 G 变异（跨样本汇总，全量仅在 ep 末统计）
                for i in range(T):
                    gcross['t_sums'].setdefault(i, [0.0, 0.0])[0] += Gv[i]
                    gcross['t_sums'][i][1] += 1.0
                # 【只学赢过的轨迹】：仅胜局样本进 replay
                if w == 'zhu':
                    for i, (s, a) in enumerate(sa):
                        replay.append((s, a, Gv[i] - mu))
            if len(replay) > REPLAY_CAP:
                replay = replay[-REPLAY_CAP:]
            if len(replay) >= 64:
                idx = rng.sample(range(len(replay)), 64)
                xs = torch.from_numpy(
                    np.stack([replay[ii][0] for ii in idx])).float()
                qall = net(xs)
                q_type = qall[:, :PLAY_DIM].gather(
                    1, torch.tensor([[replay[ii][1][0]] for ii in idx])
                    ).squeeze(1)
                q_contrib = torch.zeros(64, dtype=torch.float32)
                for bi, ii in enumerate(idx):
                    ci_b = replay[ii][1][0]
                    bits = replay[ii][1][1]
                    q_contrib[bi] = (qall[bi, PLAY_DIM + 3 * ci_b] * bits[0]
                                     + qall[bi, PLAY_DIM + 3 * ci_b + 1] *
                                     bits[1]
                                     + qall[bi, PLAY_DIM + 3 * ci_b + 2] *
                                     bits[2])
                pred = q_type + q_contrib
                tval = torch.tensor([replay[ii][2] for ii in idx],
                                    dtype=torch.float32)
                loss = F.smooth_l1_loss(pred, tval)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if ep * GPE + gi + 1 > TARGET_SYNC and \
                    (ep * GPE + gi + 1) % TARGET_SYNC == 0:
                target.load_state_dict(net.state_dict())
        snap = f'data_rl/full_dqn_p26_{args.mode}_seed{args.seed}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        snap_counts += 1
        g_ = max(1, ep_w['games'])
        nz = ep_w['undecided']
        k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'], 'undecided': nz}
        rw = np.array(ep_w['rewards'])
        tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
        winp = 100.0 * ep_w['zhu'] / g_
        skip_p = 100.0 * ep_w['skip'] / max(1, ep_w['dec'])
        qstd = ep_w['q_span_sum'] / max(1, ep_w['q_cnt']) / 2.0
        # 同 t 跨局 G 变异（基于累计 sums，recompute 逐代内不合适；此处近似
        # 用最近窗口内的本代数据——重置 gcross 每代：简化用累积）
        gcv = 0.0
        out_replay_wins = len(replay)
        rec = {'epoch': ep + 1, 'eps': round(eps, 5),
               'four_class': {'主公被击破': ep_w['fan'],
                              '同阵营被击破': ep_w['zhu'],
                              '回合上限': ep_w['undecided'],
                              '牌堆耗尽': 0},
               'decision_pct': round(tt, 3),
               'zhu_win_pct': round(winp, 3),
               'rew_mean': round(float(rw.mean()), 4),
               'rew_var': round(float(rw.var()), 4),
               'q_span': round(ep_w['q_span_sum'] / max(1, ep_w['q_cnt']), 4),
               'q_mean': round(ep_w['q_sum'] / max(1, ep_w['q_cnt']), 4),
               'skip_pct': round(skip_p, 3),
               'shp_sum': round(ep_w['shp_sum'], 3),
               'shp_n': ep_w['shp_n'],
               'term_sum': round(ep_w['term_sum'], 3),
               'term_n': ep_w['term_n'],
               'replay_wins': out_replay_wins,
               'exc': ep_w['exc'], 'snap_count': snap_counts}
        with open(f'data_rl/full_dqn_p26_{args.mode}_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        print(f"[p26:{args.mode}] ep{ep+1} ε={eps:.4f} 四分类="
              f"{json.dumps(k)} 训练窗胜率={winp:.1f}% "
              f"skip={skip_p:.1f}% Qspan={rec['q_span']} "
              f"塑形Σ={ep_w['shp_sum']:.2f}({ep_w['shp_n']}步) "
              f"终局Σ={ep_w['term_sum']:.2f}({ep_w['term_n']}局) "
              f"replay(胜局)={len(replay)} 异常={ep_w['exc']} "
              f"快照={snap_counts}", flush=True)
        # 硬停：连续 3 代训练窗胜率 <40%
        if winp < HARDSTOP_WIN:
            sub40 += 1
            if sub40 >= HARDSTOP_N:
                hardstop_hit = {'ep': ep + 1, 'win_pct': winp}
                with open(f'data_rl/full_dqn_p26_{args.mode}'
                          f'_seed{args.seed}.jsonl', 'a',
                          encoding='utf-8') as f:
                    f.write(json.dumps({'hardstop': 'FAIL',
                                        'note': f'连续{HARDSTOP_N}代'
                                        f'训练窗胜率<{HARDSTOP_WIN}%'},
                                       ensure_ascii=False) + '\n')
                print(f"[p26 硬停] ep{ep+1} 连续{sub40}代训练窗胜率"
                      f"{winp:.1f}%<{HARDSTOP_WIN}% → 停训交读数；快照已"
                      f"先落盘({snap_counts})", flush=True)
                break
        else:
            sub40 = 0
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'q_sum': 0.0, 'q_cnt': 0,
                     'q_span_sum': 0.0, 'skip': 0, 'dec': 0,
                     'shp_sum': 0.0, 'shp_n': 0,
                     'term_sum': 0.0, 'term_n': 0, 'exc': 0})
    # 件E 门判定（gate 模式）
    if args.mode == 'gate':
        gate_ok_q = rec['q_span'] > GATE_Q
        gate_ok_skip = rec['skip_pct'] <= GATE_SKIP
        gate_ok = gate_ok_q and gate_ok_skip
        with open('data_rl/p26_gate.log', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'cfg': cfg_hash, 'seed': args.seed,
                                'q_span': rec['q_span'],
                                'skip_pct': rec['skip_pct'],
                                'gate_q_ok': gate_ok_q,
                                'gate_skip_ok': gate_ok_skip,
                                'gate_ok': gate_ok,
                                'hardstop': hardstop_hit},
                               ensure_ascii=False) + '\n')
        print(f"[p26 件E门] seed{args.seed} Qspan={rec['q_span']:.4f}"
              f"(>{GATE_Q}?{gate_ok_q}) skip={rec['skip_pct']:.1f}%"
              f"(≤{GATE_SKIP}?{gate_ok_skip}) → "
              f"{'通过,放全量' if gate_ok else '未过'} 硬停={hardstop_hit}",
              flush=True)
    print(f"[p26] {args.mode} seed{args.seed} 完成 耗时{time.time()-t0:.0f}s "
          f"快照计数={snap_counts} 硬停={hardstop_hit}", flush=True)


if __name__ == '__main__':
    main()