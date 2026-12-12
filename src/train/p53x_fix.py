# -*- coding: utf-8 -*-
"""P53x-5：修好两侧槽位错位后，重跑件B。若 A-B 显著正 → 原负结果作废。"""
import os, sys, random, json, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from math import comb
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p50_ab import legal_sel_v2
from p53b_distill import full_mask, Net624
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def build(seedbase, n):
    Xs, Ys = [], []
    for i in range(n):
        rr = random.Random(seedbase*1000+i); base = RuleAI(rng=rr)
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
            if len(tgs)==0: return og(game,p)
            X = encode624(game,p,cards,pick)   # pick 特征在槽0
            y = np.zeros(3)
            en=[q for q in game.alive_players() if q.identity!='zhu']
            tag={id(q) for q in tgs}; eo=[q for q in en if id(q) in tag]
            hl = min(eo, key=lambda q:(q.hp,q.seat)) if eo else None
            if hl is None or id(hl)==id(tgs[0]): y[0]=1.0
            elif len(tgs)>=2 and id(hl)==id(tgs[1]): y[1]=1.0
            else: y[2]=1.0
            t45 = np.zeros(45); t45[ci]=1.0
            t45[12:15] = y          # ← 修正：写槽0
            Xs.append(X); Ys.append(t45)
            return og(game,p)
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
    return np.stack(Xs).astype(np.float32), np.stack(Ys).astype(np.float32)

def train(X, Y, seed, steps=3000):
    net = Net624(); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X); n=len(X)
    for it in range(steps):
        idx = np.random.RandomState((seed%40000)*1000+it).choice(n,256,replace=True)
        q = net(Xt[idx])
        v = torch.from_numpy(Y[idx,:12]) > -1e8
        loss = F.cross_entropy(q[:,:12]*v.float(), torch.from_numpy(Y[idx,:12].argmax(1))) \
             + F.mse_loss(q[:,12:45], torch.from_numpy(Y[idx,12:45]))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.0); opt.step()
    return net

def eval_arm(sdb, net, arm, n=1000, zero=False):
    bc = make_bc451(sdb); wins=[]
    for gi in range(n):
        rng = random.Random(sdb*1000+gi); base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            a, pick, q = full_mask(game, p, bc, cards)
            if a is None: return False
            tgs = _lt(game,p,pick)
            if pick.name in ('sha','juedou','guohe','shunshou') and len(tgs)>=1:
                if arm in ('A','Az'):
                    X = encode624(game,p,cards,pick)
                    if arm=='Az': X=X.copy(); X[459:474]=0.0
                    with torch.no_grad(): qa = net(torch.from_numpy(X).unsqueeze(0))[0]
                    j = int(torch.argmax(qa[12:15]).item())   # ← 修正：读槽0
                    sel=[]
                    if j==0: sel=[tgs[0]]
                    elif j==1 and len(tgs)>=2: sel=[tgs[1]]
                    elif j==2: sel=[p]
                elif arm=='B':
                    sel=[tgs[0]]
                else:
                    en=[q for q in game.alive_players() if q.identity!='zhu']
                    tag={id(q) for q in tgs}; eo=[q for q in en if id(q) in tag]
                    sel=[min(eo,key=lambda q:(q.hp,q.seat))] if eo else []
            else:
                q2 = q
                bits = tuple(1 if float(q2[12+3*a+j])>0.0 else 0.0 for j in range(3))
                sel,_ = legal_sel_v2(game,p,pick,bits)
            if not sel: return False
            game.use_card(p,pick,sel,as_card=pick); return True
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner=='zhu'))
    return wins

def mcn(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0, 2*sum(comb(n,i) for i in range(min(b,c)+1))/(2**n))
def cmp(nm, wa, wb, seed=7700):
    n=len(wa); d=[x-y for x,y in zip(wa,wb)]
    rng=random.Random(seed); bs=sorted(sum(rng.choice(d) for _ in d)/n for _ in range(4000))
    c11=sum(1 for x,y in zip(wa,wb) if x==1 and y==1)
    c10=sum(1 for x,y in zip(wa,wb) if x==1 and y==0)
    c01=sum(1 for x,y in zip(wa,wb) if x==0 and y==1)
    c00=n-c11-c10-c01
    pt=100.0*(sum(wa)-sum(wb))/n
    print(f"  [{nm}] A={100*sum(wa)/n:.1f}% B={100*sum(wb)/n:.1f}% Δ={pt:+.2f}pt "
          f"CI[{100*bs[50]:+.2f},{100*bs[3950]:+.2f}] 2×2({c11},{c10},{c01},{c00}) p={mcn(c10,c01):.2e}", flush=True)

X, Y = build(20261127, 4000)
print(f"训练 N={len(X)}")
net = train(X, Y, 20261127, steps=3000)
# 训练集拟合率
with torch.no_grad(): q = net(torch.from_numpy(X[:1500])).numpy()
ok=0; tot=0; jd=collections.Counter()
for i in range(len(q)):
    nz = np.nonzero(Y[i,12:45]>0.5)[0]
    if len(nz)!=1: continue
    slot=nz[0]//3; jt=nz[0]%3; jd[jt]+=1
    if int(np.argmax(q[i,12:15]))==jt: ok+=1
    tot+=1
print(f"训练集槽0 j 复现={100*ok/max(1,tot):.1f}%  N={tot}  j_true={dict(jd)}  多数类={100*max(jd.values())/max(1,tot):.1f}%")

for sdb,nm in ((20261127,'s1'),(20281127,'s2')):
    wA=eval_arm(sdb,net,'A'); wB=eval_arm(sdb,net,'B'); wC=eval_arm(sdb,net,'C'); wAz=eval_arm(sdb,net,'Az')
    print(f"--- {nm}: A={100*sum(wA)/1000:.1f}% B={100*sum(wB)/1000:.1f}% C={100*sum(wC)/1000:.1f}% Az={100*sum(wAz)/1000:.1f}% ---")
    cmp(f'{nm} A-vs-B', wA, wB, 8100)
    cmp(f'{nm} A-vs-C', wA, wC, 8200)
    cmp(f'{nm} A-vs-Az', wA, wAz, 8300)
