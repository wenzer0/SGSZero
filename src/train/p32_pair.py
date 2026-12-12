# -*- coding: utf-8 -*-
"""P32 补报：主判据 A vs ε 同批逐局配对（N=300 双 seed，ep1–ep5 ckpt）。"""
import sys, math, random
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src', 'train'))
sys.path.insert(0, _ROOT)
import numpy as np
import torch
from p32_vd_awr import NetVD, DIM451, run_five
from p7_eval import run_eps
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p16_mt_net import PLAY_DIM
from p20_three import paired
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def eval_A_eps(ckpt, seedbase, n=300):
    net = NetVD(DIM451)
    net.load_state_dict(torch.load(ckpt, map_location='cpu')['state_dict'])
    wa, we = [], []
    eps_c = 0
    for gi in range(n):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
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
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((PLAY_DIM,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_type = int(torch.argmax(q[:PLAY_DIM] + m0).item())
            if a_type == 11 or a_type >= n_card:
                return False
            ci = a_type
            pick = cards[ci]
            tgs = _lt(game, p, pick)
            sel = []
            for j in range(3):
                ro = float(q[PLAY_DIM + 3 * ci + j])
                if j == 0 and len(tgs) >= 1 and ro > 0:
                    sel.append(tgs[0])
                elif j == 1 and len(tgs) >= 2 and ro > 0:
                    sel.append(tgs[1])
                elif j == 2 and ro > 0:
                    sel.append(p)
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            return True
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        wa.append(int(g.winner == 'zhu'))
        d, e = run_eps(seed, 0.2)
        we.append(d)
        eps_c += e
    p = paired(wa, we, seed=9900 + seedbase % 1000)
    return (100.0 * sum(wa) / n, 100.0 * sum(we) / n,
            p['point'], p['ci'], p['cnt'], p['mcnemar'], eps_c)


for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
    for ep in (1, 3, 5):
        ck = f'data_rl/full_dqn_p32_{nm}.jsonl.ep{ep}.pt'
        try:
            a, e, pt, ci, cnt, mc, ec = eval_A_eps(ck, sdb)
            print(f"[P32 主判据 {nm} ep{ep}] A={a:.1f}% ε={e:.1f}% "
                  f"点差={pt:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                  f"2×2(AA={cnt[0]},AB={cnt[1]},BA={cnt[2]},BB={cnt[3]}) "
                  f"McN={mc:.3e} εcount={ec}")
        except FileNotFoundError:
            print(f"[P32 主判据 {nm} ep{ep}] ckpt 缺失")