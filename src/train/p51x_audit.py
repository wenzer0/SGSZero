# -*- coding: utf-8 -*-
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SINGLE = ('sha','juedou','guohe','shunshou')

def run(sdb, nm):
    bc = make_bc451(sdb)
    S = {'tot':0,'cnt':[0,0,0],'masked':[0,0,0],'lg':np.zeros(3),'nlg':0}
    for gi in range(1000):
        rng = random.Random(sdb*1000+gi)
        ai = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=ai, mode='normal'); g.recorder=None
        og = ai.use_phase_action
        def u(game,p):
            if p.identity!='zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            with torch.no_grad():
                q = bc(torch.from_numpy(seq_encode(game,p,1)[0]).unsqueeze(0), head='policy')[0]
            m0 = torch.full((12,), -1e9)
            for k in range(len(cards)): m0[k]=0.0
            m0[11]=0.0
            a = int(torch.argmax(q[:12]+m0).item())
            if a==11 or a>=len(cards): return og(game,p)
            pick = cards[a]
            if pick.name not in SINGLE: return og(game,p)
            tgs = _lt(game,p,pick)
            if len(tgs) < 2: return og(game,p)
            raw = q[12+3*a:12+3*a+3].clone()
            j = int(torch.argmax(raw).item())
            S['tot'] += 1; S['cnt'][j] += 1; S['lg'] += raw.numpy(); S['nlg'] += 1
            m2 = raw.clone(); m2[2] = -1e9
            S['masked'][int(torch.argmax(m2).item())] += 1
            return og(game,p)
        ai.use_phase_action=u; g.strat=ai
        g.run_full_game(max_rounds=100)
    t=S['tot']; c=S['cnt']; mk=S['masked']
    print(f"=== {nm} (N={t} 个「单目标牌且 len(tgs)>=2」决策点) ===")
    print(f"  未掩码 argmax: 位0={c[0]} 位1={c[1]} 位2={c[2]} → 位2(自指)占 {100*c[2]/t:.1f}%")
    print(f"  未掩码 真改变率(选 tgs[1]) = {100*c[1]/t:.2f}%")
    print(f"  掩位2 后: 位0={mk[0]} 位1={mk[1]} → 真改变率 = {100*mk[1]/t:.2f}%")
    print(f"  目标头平均 logits = {np.round(S['lg']/S['nlg'],3)}")

for sdb, nm in ((20261127,'s1'),(20281127,'s2')):
    run(sdb, nm)
