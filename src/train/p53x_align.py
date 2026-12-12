# -*- coding: utf-8 -*-
"""P53x-3：槽位错位验证 —— 标签写在 ci 槽，但特征在槽0。
①统计 ci==0 占比 ②改进标签到槽0 重训 ③对比训练集 j 复现率"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from full_dqn import act_choices, _lt
from p17b_fix_train import prior_decide
from p53b_distill import train_student, Net624
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def build(seedbase, n, label_at_slot0=False):
    Xs, Ys, cis = [], [], []
    for i in range(n):
        sd = seedbase*1000 + i
        rr = random.Random(sd); base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            pr = prior_decide(game,p)
            if pr is None: return og(game,p)
            ci = pr[0]
            if ci == 11 or ci >= len(cards): return og(game,p)
            pick = cards[ci]; tgs = _lt(game,p,pick)
            if len(tgs) == 0: return og(game,p)
            X = encode624(game,p,cards,pick)
            y = np.zeros(3)
            en = [q for q in game.alive_players() if q.identity!='zhu']
            tag = {id(q) for q in tgs}
            en_ok = [q for q in en if id(q) in tag]
            hl = min(en_ok, key=lambda q:(q.hp,q.seat)) if en_ok else None
            if hl is None or id(hl)==id(tgs[0]): y[0]=1.0
            elif len(tgs)>=2 and id(hl)==id(tgs[1]): y[1]=1.0
            else: y[2]=1.0
            t45 = np.zeros(45); t45[ci] = 1.0
            slot = 0 if label_at_slot0 else ci
            t45[12+3*slot:15+3*slot] = y
            Xs.append(X); Ys.append(t45); cis.append(ci)
            return og(game,p)
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
    return np.stack(Xs).astype(np.float32), np.stack(Ys).astype(np.float32), np.array(cis)

X, Y_bad, cis = build(20261127, 1200, label_at_slot0=False)
_, Y_ok, _     = build(20261127, 1200, label_at_slot0=True)
print(f"N={len(X)}  ci==0 占比 = {100*(cis==0).mean():.1f}%  ← 只有这些样本标签槽与特征槽对齐")
print(f"ci 分布: {collections.Counter(cis.tolist()).most_common()}")

def j_rep(net, X, Y, tag):
    with torch.no_grad(): q = net(torch.from_numpy(X)).numpy()
    ok=0; tot=0; jtrue=collections.Counter()
    for i in range(len(Y)):
        nz = np.nonzero(Y[i,12:45] > 0.5)[0]
        if len(nz)!=1: continue
        slot = nz[0]//3; jt = nz[0]%3
        jtrue[jt]+=1
        if int(np.argmax(q[i, 12+slot*3:12+slot*3+3]))==jt: ok+=1
        tot+=1
    maj = 100*max(jtrue.values())/max(1,tot)
    print(f"  [{tag}] j 复现={100*ok/max(1,tot):.1f}% (多数类={maj:.1f}%, N={tot})  j_true分布={dict(jtrue)}")

print("\n训练 2000 steps ...")
for tag, Y in (("标签在 ci 槽（交付原样）", Y_bad), ("标签在槽0（对齐）", Y_ok)):
    net = train_student(X, Y, 20261127, steps=2000)
    j_rep(net, X, Y, tag)
