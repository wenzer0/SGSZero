# -*- coding: utf-8 -*-
"""P58x-2：真实动作级一致率（不是胜数组）
记录每局的 sel 目标选择序列，比较 A vs C、A' vs C、B vs C。"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p40a_respond import make_bc451
from p50_ab import legal_sel_v2
from p51_ab import encode624
from p54b_repro import build_train, train_student, full_mask
from p55c_awr import awr_micro, collect_selfplay
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def run_with_trace(sdb, net, arm, n=300):
    """返回每局的目标选择轨迹（tuple of seat or None）"""
    bc = make_bc451(sdb); traces = []
    for gi in range(n):
        sd = sdb*1000+gi
        rng = random.Random(sd); base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        tr = []
        def u(game, p):
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            a, pick = full_mask(game, p, bc, cards)
            if a is None: return False
            tgs = _lt(game,p,pick)
            if pick.name in ('sha','juedou','guohe','shunshou') and len(tgs)>=2:
                if arm in ('A','Az','V2'):
                    X = encode624(game,p,cards,pick)
                    with torch.no_grad(): qa = net(torch.from_numpy(X).unsqueeze(0))[0]
                    j = int(torch.argmax(qa[12:15]).item())
                    sel = [tgs[0]] if j==0 else ([tgs[1]] if j==1 else [p])
                elif arm=='B':
                    sel=[tgs[0]]
                else:
                    en=[q for q in game.alive_players() if q.identity!='zhu']
                    tag={id(q) for q in tgs}; eo=[q for q in en if id(q) in tag]
                    sel=[min(eo,key=lambda q:(q.hp,q.seat))] if eo else []
                tr.append(tuple(x.seat if x is not None else -1 for x in sel))
            elif pick.name in ('sha','juedou','guohe','shunshou') and len(tgs)==1:
                tr.append((tgs[0].seat,)); sel=[tgs[0]]
            else:
                bits=(1.0,1.0,0.0)
                sel,_ = legal_sel_v2(game,p,pick,bits)
                tr.append(tuple(x.seat if x is not None else -1 for x in sel))
            if not sel: return False
            game.use_card(p,pick,sel,as_card=pick); return True
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
        traces.append(tuple(tr))
    return traces, [1 if g.winner=='zhu' else 0 for _ in range(1)]

def agree_traces(t1, t2):
    same = sum(1 for a,b in zip(t1,t2) if a==b)
    return same, len(t1)

X, Yc, J = build_train(20261127, n=1500)
net, jacc, *_ = train_student(X, Yc, J, 20261127, steps=2000)

sdb = 20261127
tA,_ = run_with_trace(sdb, net, 'A', n=200)
tB,_ = run_with_trace(sdb, net, 'B', n=200)
tC,_ = run_with_trace(sdb, net, 'C', n=200)
data = collect_selfplay(sdb, net, n_games=60)
net2 = awr_micro(net, data, steps=125, mode='V2')
tV2,_ = run_with_trace(sdb, net2, 'A', n=200)

print("=== 动作级（目标选择序列）逐局一致数 ===")
for nm, t1, t2 in (('A  vs C', tA, tC), ("A' vs C", tV2, tC),
                   ('B  vs C', tB, tC), ('A  vs B', tA, tB)):
    s, n = agree_traces(t1, t2)
    print(f"  {nm}: {s}/{n} ({100*s/n:.1f}%)")
print()
print("注：动作级一致的基线 ≈ 1/(目标数) 级别，远低于胜数组的 ~90%，有鉴别力。")
