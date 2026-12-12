# -*- coding: utf-8 -*-
"""P17 阶段 B：RL（2026-11-15 执行令，配置与阶段 A 同批写死）。

以阶段 A 追平后的 ckpt（full_dqn_p17_seed{seed}.jsonl.ep120.pt）为起点
做 RL；唯一变量 = 初始化策略（阶段 A 已把 a 格 45 槽序列注入）。
其余全部沿用：45 槽、60 维、γ0.99、r=0.1×(d_own−d_enemy)、终局 ±1、
replay 20000、target 每 300、Adam lr 1e-3、120×25 局、ε 0.05→0 线性、
双 seed 20261127/20281127、逐代快照先于 any early-return 落盘。
主判据不变（vs ε 配对差 CI 下界转正）。
硬护栏：异常计数、禁止 try 吞异常、逐代快照计数、d_own/d_enemy 分列。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p16_mt_net import FullBCMT, PLAY_DIM
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300
EPS0 = 0.05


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
    ap.add_argument('--init', type=str,
                    default='data_rl/full_dqn_p17_seed{seed}.jsonl.ep120.pt')
    args = ap.parse_args()
    init_ckpt = args.init.format(seed=args.seed)
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': 60, 'net': 'FullBCMT 45槽',
              'init': init_ckpt,
              'stage': 'B(RL, 阶段A追平ckpt起点)',
              'env_hash': '270fe99418e0',
              'space': '45槽(牌型12×目标位33)',
              'eps_formula': f'{EPS0}*(1-ep/{args.epochs-1})',
              'output': f'full_dqn_p17rl_seed{args.seed}'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p17rl] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} init={init_ckpt} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    net = FullBCMT(60)
    sd = torch.load(init_ckpt, map_location='cpu')['state_dict']
    net.load_state_dict(sd)   # 阶段 A 追平后 ckpt（完整网络）
    print(f"[p17rl] 参数量={sum(p.numel() for p in net.parameters())} "
          f"in_dim=60 初始={init_ckpt}", flush=True)
    target = FullBCMT(60)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0, 'ent_sum': 0.0, 'ent_cnt': 0,
            'disc_agent': 0, 'disc_total': 0, 'q_sum': 0.0, 'q_cnt': 0,
            'q_span_sum': 0.0, 'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
            'multi_target': 0, 'exc': 0}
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
                if p.identity != 'zhu':
                    return og(game, p)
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
                mask_type = torch.full((PLAY_DIM,), -1e9)
                for k in range(n_card):
                    mask_type[k] = 0.0
                mask_type[11] = 0.0
                valid = [k for k in range(PLAY_DIM) if mask_type[k] == 0.0]
                if valid:
                    pv = torch.softmax(q[:PLAY_DIM][valid], 0)
                    h = float(-(pv * torch.log2(pv + 1e-12)).sum()) \
                        / math.log2(max(2, len(valid)))
                    ep_w['ent_sum'] += h
                    ep_w['ent_cnt'] += 1
                ep_w['q_sum'] += float(q[:PLAY_DIM].mean())
                ep_w['q_span_sum'] += float(q[:PLAY_DIM].max() -
                                            q[:PLAY_DIM].min())
                ep_w['q_cnt'] += 1
                if rng.random() < eps:
                    a_type = rng.choice(valid)
                else:
                    a_type = int(torch.argmax(q[:PLAY_DIM] +
                                              mask_type).item())
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                tgt_bits = []
                for j in range(3):
                    val = 0.0
                    if j == 0 and len(tgs) >= 1:
                        val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 \
                            else 0.0
                    elif j == 1 and len(tgs) >= 2:
                        val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 \
                            else 0.0
                    elif j == 2:
                        val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 \
                            else 0.0
                    tgt_bits.append(val)
                sel = []
                if tgt_bits[0] and len(tgs) >= 1:
                    sel.append(tgs[0])
                if tgt_bits[1] and len(tgs) >= 2:
                    sel.append(tgs[1])
                if tgt_bits[2]:
                    sel.append(p)
                if len(sel) >= 2:
                    ep_w['multi_target'] += 1
                a_enc = (ci, tuple(int(b) for b in tgt_bits))
                sa.append((s, a_enc))
                ep_w['tgt'] += 1
                ep_w['ti1'] += int(tgt_bits[1] == 1)
                bo = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity != p.identity)
                be = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity == p.identity)
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception as e:
                    ep_w['exc'] += 1
                    raise                      # 禁止吞异常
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
            g.run_full_game(max_rounds=100)    # 异常显式抛出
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
                xs = torch.from_numpy(
                    np.stack([replay[ii][0] for ii in idx])).float()
                qall = net(xs)
                q_type = qall[:, :PLAY_DIM].gather(
                    1, torch.tensor([[replay[ii][1][0]]
                                     for ii in idx])).squeeze(1)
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
        snap = f'data_rl/full_dqn_p17rl_seed{args.seed}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        snap_counts += 1
        g_ = max(1, ep_w['games'])
        nz = ep_w['undecided']
        k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'], 'undecided': nz}
        rw = np.array(ep_w['rewards'])
        tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
        d_use = 100.0 * ep_w['disc_agent'] / max(1, ep_w['disc_total'])
        rec = {'epoch': ep + 1, 'eps': round(eps, 5),
               'four_class': k, 'decision_pct': round(tt, 3),
               'rew_mean': round(float(rw.mean()), 4),
               'rew_var': round(float(rw.var()), 4),
               'zhu_win_pct': round(100.0 * ep_w['zhu'] / g_, 3),
               'cond_zhu_win': round(100.0 * ep_w['zhu'] /
                                     max(1, ep_w['zhu'] + ep_w['fan']), 3),
               'ti1_pct': round(100.0 * ep_w['ti1'] / max(1, ep_w['tgt']), 3),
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
               'exc': ep_w['exc'], 'snap_count': snap_counts}
        with open(f'data_rl/full_dqn_p17rl_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        print(f"[p17rl] ep{ep+1} ε={eps:.4f} 四分类={json.dumps(k)} "
              f"决出率={tt:.1f}% 主胜={100.0*ep_w['zhu']/g_:.1f}% "
              f"reward均/方差={rw.mean():+.3f}/{rw.var():.4f} "
              f"ti1={rec['ti1_pct']}% 熵={rec['ent_norm']} "
              f"Q均值={rec['q_mean']} Qspan={rec['q_span']} "
              f"弃牌={d_use:.1f}%({ep_w['disc_agent']}/{ep_w['disc_total']}) "
              f"多目标={ep_w['multi_target']} "
              f"own/enemy={ep_w['own_sum']:.0f}/{ep_w['enemy_sum']:.0f} "
              f"异常={ep_w['exc']} 快照={snap_counts}", flush=True)
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'ti1': 0, 'tgt': 0,
                     'ent_sum': 0.0, 'ent_cnt': 0,
                     'disc_agent': 0, 'disc_total': 0,
                     'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
                     'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
                     'multi_target': 0, 'exc': 0})
    print(f"[p17rl] 完成 seed{args.seed} 耗时 {time.time()-t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()