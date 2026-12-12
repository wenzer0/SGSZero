# -*- coding: utf-8 -*-
"""P59x-2：真正的动作级一致 = 比较「实际选中的目标 seat」，不是 j 索引。
j=0 在不同局面指向不同目标；seat 才是行为。
同时对「同局面」做严格对齐：只在两臂走到同一状态时比较。"""
import os, sys, hashlib, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student
from p55c_awr import awr_micro, collect_selfplay
from p40a_respond import make_bc451
from p51_ab import encode624
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
SEED_SC = 20261127

def run_seat_trace(sdb, net, arm, n=200):
    """记录 (状态指纹, 选中目标 seat)，状态指纹用于严格对齐。
    注意：状态指纹只含「自己手牌+血量+回合」，不含敌人手牌（不可观测）。"""
    bc = make_bc451(sdb); traces=[]; wins=[]
    for gi in range(n):
        sd = sdb*1000+gi
        rng = random.Random(sd); base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action; tr=[]
        def u(game, p):
            if p.identity!='zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            s2 = seq_encode(game,p,1)[0]
            x2 = torch.from_numpy(s2).unsqueeze(0)
            with torch.no_grad(): q = bc(x2, head='policy')[0]
            nc = len(cards); m0 = torch.full((12,), -1e9)
            for k in range(nc): m0[k]=0.0
            m0[11]=0.0
            if p.hp >= p.maxHp:
                for k in range(nc):
                    if cards[k].name=='tao': m0[k]=-1e9
            a = int(torch.argmax(q[:12]+m0).item())
            if a==11 or a>=nc: return False
            pick = cards[a]; tgs = _lt(game,p,pick)
            if pick.name in ('sha','juedou','guohe','shunshou') and len(tgs)>=2:
                if arm in ('A','Az'):
                    X = encode624(game,p,cards,pick)
                    with torch.no_grad(): qa = net(torch.from_numpy(X).unsqueeze(0))[0]
                    j = int(torch.argmax(qa[12:15]).item())
                    sel=[tgs[0]] if j==0 else ([tgs[1]] if j==1 else [p])
                elif arm=='B':
                    sel=[tgs[0]]
                else:
                    en=[q for q in game.alive_players() if q.identity!='zhu']
                    tag={id(q) for q in tgs}; eo=[q for q in en if id(q) in tag]
                    sel=[min(eo,key=lambda q:(q.hp,q.seat))] if eo else []
                fp = hashlib.md5(s2.tobytes()).hexdigest()[:12]
                tr.append((fp, tuple(x.seat for x in sel)))
            elif pick.name in ('sha','juedou','guohe','shunshou') and len(tgs)==1:
                sel=[tgs[0]]
                fp = hashlib.md5(s2.tobytes()).hexdigest()[:12]
                tr.append((fp, tuple(x.seat for x in sel)))
            else:
                bits=(1.0,1.0,0.0); sel,_=legal_sel_v2(game,p,pick,bits)
            if not sel: return False
            game.use_card(p,pick,sel,as_card=pick); return True
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner=='zhu')); traces.append(tr)
    return wins, traces

def agree_on_same_state(t1, t2):
    """严格口径：只在「同一个状态指纹」上比较选中的 seat。"""
    d1 = {fp: sel for fp, sel in t1}   # 同局内状态唯一
    d2 = {fp: sel for fp, sel in t2}
    common = set(d1) & set(d2)
    if not common: return None
    agr = sum(1 for fp in common if d1[fp]==d2[fp])
    return agr, len(common)

X, Yc, J = build_train(SEED_SC, n=1200); X,Yc,J = X[:4000],Yc[:4000],J[:4000]
net, jacc, *_ = train_student(X, Yc, J, SEED_SC, steps=1500)
print(f"学生 j_acc={100*jacc:.1f}%\n")

n=150
wA, tA = run_seat_trace(SEED_SC, net, 'A', n=n)
wB, tB = run_seat_trace(SEED_SC, net, 'B', n=n)
wC, tC = run_seat_trace(SEED_SC, net, 'C', n=n)
data = collect_selfplay(SEED_SC, net, n_games=60)
net2 = awr_micro(net, data, steps=125, mode='V2')
wAp, tAp = run_seat_trace(SEED_SC, net2, 'A', n=n)

print("=== 严格同局面口径：比较「实际选中的目标 seat」 ===")
for nm, a, b in (('A vs C', tA, tC), ("A' vs C", tAp, tC), ('B vs C', tB, tC), ('A vs B', tA, tB)):
    tot_a=tot_c=0; neq=0
    for s1,s2 in zip(a,b):
        r = agree_on_same_state(s1,s2)
        if r is None: continue
        tot_a += r[0]; tot_c += r[1]; neq += 1
    print(f"  {nm}: {tot_a}/{tot_c} = {100*tot_a/max(1,tot_c):.1f}%  (有共同状态的局 {neq}/{n})")
