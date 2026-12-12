# -*- coding: utf-8 -*-
"""P49x-B：目标杠杆能否迁移到 BC 牌序？四臂直接配对。
B      = BC牌 + tgs[0]（BC 原始，legal）
B_L1   = BC牌 + 血低目标
B_A1   = BC牌 + 正确禁桃(作用在 BC 的 pick 上) + tgs[0]
B_A1L1 = BC牌 + 正确禁桃 + 血低目标
"""
import os, sys, json, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from math import comb
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p40a_respond import make_bc451
from p48_legal import legal_sel
from p49_target import pick_one
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def mcn(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2*sum(comb(n, i) for i in range(min(b, c)+1))/(2**n))

def run(sdb, arm, n=1000):
    bc = make_bc451(sdb)
    wins = []
    for gi in range(n):
        sd = sdb*1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder = None
        og = base.use_phase_action
        def u_phase(game, p):
            if p.identity != 'zhu': return og(game, p)
            if not (getattr(p, 'hand', []) or []): return og(game, p)
            cards = act_choices(p)
            if not cards: return og(game, p)
            s2 = seq_encode(game, p, 1)[0]
            with torch.no_grad():
                q = bc(torch.from_numpy(s2).unsqueeze(0), head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card): m0[k] = 0.0
            m0[11] = 0.0
            # A1 正确实现：满血时把 tao 槽置 -1e9 后重新 argmax（不跳过回合）
            if arm in ('B_A1', 'B_A1L1') and p.hp >= p.maxHp:
                for k in range(n_card):
                    if cards[k].name == 'tao':
                        m0[k] = -1e9
            a = int(torch.argmax(q[:12] + m0).item())
            if a == 11 or a >= n_card: return False
            pick = cards[a]
            sel, bits = legal_sel(game, p, pick, (0.0, 0.0, 0.0))
            if arm in ('B_L1', 'B_A1L1') and len(sel) == 1 and sel[0] is not p:
                tgs = _lt(game, p, pick)
                t = pick_one(game, p, 'L1', tgs)
                if t is not None: sel[0] = t
            if not sel: return False
            game.use_card(p, pick, sel, as_card=pick)
            return True
        base.use_phase_action = u_phase; g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
    return wins

def cmp(nm, wa, wb, seed):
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
    return [nm, 100*sum(wa)/n, 100*sum(wb)/n, pt, 100*bs[50], 100*bs[3950], [c11, c10, c01, c00], p]

def main():
    out = []
    for sdb, snm in ((20261127, 's1'), (20281127, 's2')):
        print(f"--- {snm} ---", flush=True)
        W = {}
        for arm in ('B', 'B_L1', 'B_A1', 'B_A1L1'):
            W[arm] = run(sdb, arm)
            print(f"  [{snm} {arm}] 胜率={100*sum(W[arm])/1000:.1f}%", flush=True)
        out.append(cmp(f'{snm} B_L1-vs-B     (目标杠杆迁移)', W['B_L1'], W['B'], 7100))
        out.append(cmp(f'{snm} B_A1-vs-B     (禁桃真效果)', W['B_A1'], W['B'], 7200))
        out.append(cmp(f'{snm} B_A1L1-vs-B_A1(禁桃后加目标)', W['B_A1L1'], W['B_A1'], 7300))
        out.append(cmp(f'{snm} B_A1L1-vs-B   (总提升)', W['B_A1L1'], W['B'], 7400))
    json.dump(out, open('data_rl/p49x_bc.json', 'w'), ensure_ascii=False, indent=1)
    print('[done] data_rl/p49x_bc.json')


if __name__ == '__main__':
    main()
