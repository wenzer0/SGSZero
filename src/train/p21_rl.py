# -*- coding: utf-8 -*-
"""P21 通道 B：RL 451 维（2026-11-15 执行令通道 B；与 60 维同配置两样本独立 CI）。

输入表示 = 451 维（act_choices 顺序展开候选序列：32 牌型 + 8 优先级 + 存在
= 41 × 11）。动作空间 = 45 槽（12 牌型 + 33 目标位）同 P16。其余全部沿用：
γ0.99、r=0.1×(d_own−d_enemy)、终局 ±1、replay 20000、target 每 300、
Adam lr 1e-3、120×25、ε 0.05→0 线性、双 seed 20261127/20281127、
逐代快照先于任何 early-return 落盘并报计数；参数量报实际整数 <5e8。
相对 60 维对比用【两样本独立 CI】（跨运行局不同批，不用逐局配对）。
端评：固定尺五臂主胜 + 三级门槛（①追平 a 格 42.0/45.3、②追平 prior
57.3/59.3、③超越 prior）+ 主判据 vs ε（本运行内重采）——由 p21_rl_eval.py。
异常显式抛出、异常计数整数、d_own/d_enemy 分列。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from p20_three import NetIn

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
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': DIM451, 'net': 'NetIn 451→256→256→45',
              'input': '451维(act_choices顺序候选: 32牌型+8优先级+存在=41×11)',
              'action': '45槽(12牌型+33目标位) 同P16',
              'env_hash': '270fe99418e0',
              'eps_formula': f'{EPS0}*(1-ep/{args.epochs-1})',
              'output': f'full_dqn_p21b_seed{args.seed}',
              'note': '通道B RL 451维; 横比60维用两样本独立CI非配对'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p21rl] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = NetIn(DIM451)
        print(f"[p21rl] 参数量={sum(p.numel() for p in n.parameters())} "
              f"(<5e8)", flush=True)
        return
    net = NetIn(DIM451)
    target = NetIn(DIM451)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0,
            'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
            'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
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
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                tgt_bits = []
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
        snap = f'data_rl/full_dqn_p21b_seed{args.seed}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        snap_counts += 1
        g_ = max(1, ep_w['games'])
        nz = ep_w['undecided']
        k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'], 'undecided': nz}
        rw = np.array(ep_w['rewards'])
        tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
        rec = {'epoch': ep + 1, 'eps': round(eps, 5),
               'four_class': k, 'decision_pct': round(tt, 3),
               'rew_mean': round(float(rw.mean()), 4),
               'rew_var': round(float(rw.var()), 4),
               'zhu_win_pct': round(100.0 * ep_w['zhu'] / g_, 3),
               'cond_zhu_win': round(100.0 * ep_w['zhu'] /
                                     max(1, ep_w['zhu'] + ep_w['fan']), 3),
               'ti1_pct': round(100.0 * ep_w['ti1'] / max(1, ep_w['tgt']), 3),
               'q_mean': round(ep_w['q_sum'] / max(1, ep_w['q_cnt']), 4),
               'q_span': round(ep_w['q_span_sum'] / max(1, ep_w['q_cnt']), 4),
               'multi_target': ep_w['multi_target'],
               'd_own_sum': round(ep_w['own_sum'], 3),
               'd_enemy_sum': round(ep_w['enemy_sum'], 3),
               'exc': ep_w['exc'], 'snap_count': snap_counts}
        with open(f'data_rl/full_dqn_p21b_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        print(f"[p21rl] ep{ep+1} ε={eps:.4f} 四分类={json.dumps(k)} "
              f"决出率={tt:.1f}% 主胜={100.0*ep_w['zhu']/g_:.1f}% "
              f"reward={rw.mean():+.3f}/{rw.var():.4f} "
              f"ti1={rec['ti1_pct']}% Qm={rec['q_mean']} Qs={rec['q_span']} "
              f"多目标={ep_w['multi_target']} "
              f"own/enemy={ep_w['own_sum']:.0f}/{ep_w['enemy_sum']:.0f} "
              f"异常={ep_w['exc']} 快照={snap_counts}", flush=True)
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'ti1': 0, 'tgt': 0,
                     'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
                     'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
                     'multi_target': 0, 'exc': 0})
    print(f"[p21rl] 完成 seed{args.seed} 耗时 {time.time()-t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()