# -*- coding: utf-8 -*-
"""P41 件A v2：rollout 裁决（候选集修正 + 全量）。

测量缺陷修复：
  (1) 随机点候选 = 【全部合法候选】（不只前 5）——prior/BC 动作含在内；
  (2) rollout 全 0 点跳过（快照不可执行动作时不计）；
  (3) 每点 K=3、共享续演 seed（配对有效）；日志写明「续演 zhu 侧 RuleAI、
      同状态所有候选同续演策略 → 排序有效、不声称绝对胜率」。
分歧点 N=150、随机点 N=120，双 seed。
必报：分歧点 μ(P(a_prior)−P(a_BC)) 与三比例；随机点「prior 是 rollout
argmax」比例。
判据：分歧点 BC 更好≥40% → BC451 已含超越教师信号；
      随机点 prior 最优≤80% → 有头空间 Expert Iteration 可行；
      ≥90% → 教师近最优、须换数据/教师层。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from p41_rollout import bc_action, prior_action, rollout_win
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
NDIV = 150
NRAND = 120
K = 3


def cands_all(snap, zp):
    """全部合法候选（含 prior/BC 动作名在内）。"""
    cards = act_choices(zp)
    cands = []
    for c in cards:
        tgs = _lt(snap, zp, c)
        bts = tuple(1 if j < min(len(tgs), 2) else 0 for j in range(3))
        cands.append({'name': c.name, 'bits': bts, 'n_tgs': len(tgs)})
    return cands


def collect_v2(seedbase, bc_net, n_div, n_rand, games_cap=300):
    """收集快照(深拷贝)点：分歧 n_div / 一致 n_rand。返回快照点列表。"""
    div, same = [], []
    for gi in range(games_cap):
        if len(div) >= n_div and len(same) >= n_rand:
            break
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            ab = bc_action(bc_net, game, p)
            ap = prior_action(game, p)
            if ab is None or ap is None:
                return og(game, p)
            diff = ab['name'] != ap['name']
            if not ((diff and len(div) < n_div) or
                    (not diff and len(same) < n_rand)):
                return og(game, p)
            snap = copy.deepcopy(game)
            zp = None
            for pl in snap.players:
                if pl.identity == 'zhu':
                    zp = pl
                    break
            if zp is None:
                return og(game, p)
            snaps_c = cands_all(snap, zp)
            names = [c['name'] for c in snaps_c]
            if ab['name'] not in names or ap['name'] not in names:
                return og(game, p)
            idx = {c['name']: c for c in snaps_c}
            entry = (snap, zp, idx[ab['name']], idx[ap['name']], snaps_c)
            if diff:
                div.append(entry)
            else:
                same.append(entry)
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
    return div, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--quick', type=int, default=0)
    args = ap.parse_args()
    nd = 40 if args.quick else NDIV
    nr = 30 if args.quick else NRAND
    cfg = {'script': SCRIPT_HASH, 'NDIV': nd, 'NRAND': nr, 'K': K,
           'notes': '件A v2: 候选=全部合法、跳全0点、续演RuleAI同seed配对',
           'judge': '分歧BC更好≥40%→超教师; 随机prior最优≤80%→EI可行'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p41a2] config hash={cfg_hash} quick={args.quick}",
          flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        div, same = collect_v2(sdb, bc, nd, nr)
        nd_ = len(div)
        nr_ = len(same)
        # 分歧点
        d_diffs, d_prior, d_bc, d_tie = [], 0, 0, 0
        for snap, zp, a_bc, a_pr, _ in div[:nd_]:
            wb = sum(rollout_win(snap, zp, a_bc, seed=101 + j * 17)
                     for j in range(K)) / K
            wp = sum(rollout_win(snap, zp, a_pr, seed=101 + j * 17)
                     for j in range(K)) / K
            if wb == 0.0 and wp == 0.0:
                continue    # 全 0（快照不可执行）跳过
            d_diffs.append(wp - wb)
            if wp - wb > 0.05:
                d_prior += 1
            elif wb - wp > 0.05:
                d_bc += 1
            else:
                d_tie += 1
        mu = float(np.mean(d_diffs)) if d_diffs else float('nan')
        nv = len(d_diffs)
        # 随机点 prior 最优
        r_prior_opt = 0
        r_valid = 0
        for snap, zp, a_bc, a_pr, cands in same[:nr_]:
            p_vals = {}
            for a in cands:
                p_vals[a['name']] = sum(
                    rollout_win(snap, zp, a, seed=11 + j * 29)
                    for j in range(K)) / K
            if not p_vals:
                continue
            if max(p_vals.values()) == 0.0:
                continue    # 全 0 跳过
            r_valid += 1
            best = max(p_vals, key=p_vals.get)
            if a_pr['name'] == best:
                r_prior_opt += 1
        line = (f"[p41a2 {nm}] 分歧点 n={nv}: μ={mu:+.3f} "
                f"prior更好={d_prior} BC更好={d_bc} 持平={d_tie} | "
                f"随机点 valid={r_valid}/{nr_}: "
                f"prior最优={100.0*r_prior_opt/max(1,r_valid):.1f}%"
                f"({r_prior_opt}/{max(1,r_valid)})")
        print(line, flush=True)
        with open('data_rl/p41_a.log', 'a', encoding='utf-8') as f:
            f.write(line + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()