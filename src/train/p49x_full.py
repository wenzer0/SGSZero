# -*- coding: utf-8 -*-
"""P49x 完整六臂配对矩阵（legal 解码，逐局数组落盘）。"""
import os, sys, json, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from math import comb
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p48_legal import legal_sel
from p49_target import pick_one
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def mcn(b, c):
    n = b+c
    if n == 0: return 1.0
    return min(1.0, 2*sum(comb(n, i) for i in range(min(b, c)+1))/(2**n))

def run(sdb, arm, n=1000):
    """arm: base(P+tgs0) P_L1 B B_L1 B_A1 B_A1L1"""
    bc = make_bc451(sdb)
    wins = []
    for gi in range(n):
        rng = random.Random(sdb*1000+gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder = None
        og = base.use_phase_action
        def u_phase(game, p):
            if p.identity != 'zhu': return og(game, p)
            if not (getattr(p, 'hand', []) or []): return og(game, p)
            cards = act_choices(p)
            if not cards: return og(game, p)
            n_card = len(cards)
            if arm.startswith('P'):
                pr = prior_decide(game, p)
                if pr is None: return False
                ci, bits = pr
                if ci == 11 or ci >= n_card: return False
                pick = cards[ci]
            else:
                s = seq_encode(game, p, 1)[0]
                with torch.no_grad():
                    q = bc(torch.from_numpy(s).unsqueeze(0), head='policy')[0]
                m0 = torch.full((12,), -1e9)
                for k in range(n_card): m0[k] = 0.0
                m0[11] = 0.0
                if 'A1' in arm and p.hp >= p.maxHp:
                    for k in range(n_card):
                        if cards[k].name == 'tao': m0[k] = -1e9
                ci = int(torch.argmax(q[:12] + m0).item())
                if ci == 11 or ci >= n_card: return False
                pick = cards[ci]
            sel, _ = legal_sel(game, p, pick, (1.0, 1.0, 0.0))
            if arm.endswith('L1') and len(sel) == 1 and sel[0] is not p:
                t = pick_one(game, p, 'L1', _lt(game, p, pick))
                if t is not None: sel[0] = t
            if not sel: return False
            game.use_card(p, pick, sel, as_card=pick)
            return True
        base.use_phase_action = u_phase; g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
    return wins

def cmp(nm, wa, wb, seed=6600):
    n = len(wa); diffs = [u-v for u, v in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs)/n for _ in range(4000))
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c00 = n-c11-c10-c01
    pt = 100.0*(sum(wa)-sum(wb))/n
    p = mcn(c10, c01)
    print(f"  [{nm}] A={100*sum(wa)/n:.1f}% B={100*sum(wb)/n:.1f}% Δ={pt:+.2f}pt "
          f"CI[{100*bs[50]:+.2f},{100*bs[3950]:+.2f}] 2×2({c11},{c10},{c01},{c00}) p={p:.2e}",
          flush=True)
    return dict(nm=nm, a=100*sum(wa)/n, b=100*sum(wb)/n, pt=pt,
                lo=100*bs[50], hi=100*bs[3950], cnt=[c11,c10,c01,c00], p=p)

ARMS = ('base', 'P_L1', 'B', 'B_L1', 'B_A1', 'B_A1L1')
def main():
    allw = {}; out = []
    for sdb, snm in ((20261127, 's1'), (20281127, 's2')):
        print(f"--- {snm} ---", flush=True)
        W = {}
        for a in ARMS:
            W[a] = run(sdb, a)
            allw[f'{snm}_{a}'] = W[a]
            print(f"  [{snm} {a}] {100*sum(W[a])/1000:.1f}%", flush=True)
        out.append(cmp(f'{snm} B_A1L1-vs-base  (组合 vs 规则基线)', W['B_A1L1'], W['base'], 6100))
        out.append(cmp(f'{snm} B_A1L1-vs-P_L1  (BC+A1 vs prior 牌)', W['B_A1L1'], W['P_L1'], 6200))
        out.append(cmp(f'{snm} B_A1-vs-P      (BC+A1 vs prior，无目标规则)', W['B_A1'], W['base'], 6300))
        out.append(cmp(f'{snm} P_L1-vs-base   (目标规则在 prior 牌上)', W['P_L1'], W['base'], 6400))
    np.savez('data_rl/p49x_full.npz', **{k: np.array(v) for k, v in allw.items()})
    json.dump(out, open('data_rl/p49x_full.json', 'w'), ensure_ascii=False, indent=1)
    print('[done] data_rl/p49x_full.{npz,json}')

if __name__ == '__main__':
    main()
