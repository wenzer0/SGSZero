# -*- coding: utf-8 -*-
"""P50x：隔离 451 噪声 —— 只给目标位特征时目标是否可学"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p50b_cv import feats_global, pick_l1, SINGLE_TGT_NAMES
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

E132, E6, E451, y = [], [], [], []
for gi in range(1500):
    rng = random.Random(20261127*1000+gi)
    ai = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=ai, mode='normal'); g.recorder=None
    og = ai.use_phase_action
    def u_phase(game, p):
        if p.identity != 'zhu': return og(game,p)
        if not (getattr(p,'hand',[]) or []): return og(game,p)
        cards = act_choices(p)
        if not cards: return og(game,p)
        for k,c in enumerate(cards[:11]):
            if c.name in SINGLE_TGT_NAMES:
                tgs = _lt(game,p,c)
                if len(tgs)>=2:
                    hl = pick_l1(game,p,tgs)
                    if hl is not None:
                        sl = np.zeros(11*3*4)
                        for k2,c2 in enumerate(cards[:11]):
                            if c2.name not in SINGLE_TGT_NAMES: continue
                            t2 = _lt(game,p,c2)
                            for j in range(3):
                                if j < len(t2):
                                    q=t2[j]; o=(k2*3+j)*4
                                    sl[o:o+4]=[1.0, q.hp/max(1,q.maxHp), len(q.hand or []), float(q.seat)]
                        E132.append(sl)
                        E451.append(seq_encode(game,p,1)[0])
                        # 最小 6 维：目标槽的两个目标 hp/seat + 目标数
                        o=k*3*4
                        E6.append(np.array([sl[o+1], sl[o+4+1], sl[o+3], sl[o+4+3],
                                            len(tgs), float(k)]))
                        y.append(0.0 if id(hl)==id(tgs[0]) else 1.0)
                    return False
        return og(game,p)
    ai.use_phase_action=u_phase; g.strat=ai
    g.run_full_game(max_rounds=100)

y=np.array(y,dtype=np.float32)
E132=np.array(E132,dtype=np.float32); E6=np.array(E6,dtype=np.float32); E451=np.array(E451,dtype=np.float32)
print(f"N={len(y)} 多数类={100*max(y.mean(),1-y.mean()):.1f}%")

class MLP(nn.Module):
    def __init__(s,d):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
        for m in s.net.modules():
            if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(s,x): return s.net(x)

def cv(X, yy, K=5, iters=1500, seed=31):
    n=len(X); perm=np.random.RandomState(seed).permutation(n); fs=n//K; acc=[]; maj=[]
    for fi in range(K):
        ho=perm[fi*fs:(fi+1)*fs]; tr=np.concatenate([perm[:fi*fs],perm[(fi+1)*fs:]])
        m=float((yy[tr]>0.5).mean()); maj.append(max(m,1-m))
        net=MLP(X.shape[1]); opt=torch.optim.Adam(net.parameters(), lr=1e-3)
        Xtr=torch.from_numpy(X[tr]); ytr=torch.from_numpy(yy[tr]).unsqueeze(1)
        for it in range(iters):
            idx=np.random.RandomState(fi*100+it).choice(len(tr),256,replace=True)
            loss=F.binary_cross_entropy_with_logits(net(Xtr[idx]), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): ph=net(torch.from_numpy(X[ho])).sigmoid().numpy().ravel()
        acc.append(float(((ph>0.5)==(yy[ho]>0.5)).mean()))
    return 100*np.mean(acc), 100*np.std(acc), 100*np.mean(maj)

print(f"{'编码':30s} {'CV acc':>8s} {'多数类':>8s}")
for nm,X in (('E6  最小(目标槽6维)',E6),('E132 全槽目标位',E132),('E451 仅手牌',E451)):
    a,s,mj=cv(X,y); print(f"{nm:30s} {a:7.1f}% {mj:7.1f}%  (sd {s:.1f})")
