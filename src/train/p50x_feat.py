# -*- coding: utf-8 -*-
"""P50x 特征消融：E451 / E525(交付，含泄漏维) / E524(去泄漏) / E591(按目标位组织)"""
import os, sys, random, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p50b_cv import feats_global, feats_slot, pick_l1, SINGLE_TGT_NAMES
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def enc591(g, p, cards):
    base = seq_encode(g, p, 1)[0]; gd = feats_global(g, p)
    sl = np.zeros(11*3*4, dtype=np.float64)
    for k, c in enumerate(cards[:11]):
        if c.name not in SINGLE_TGT_NAMES: continue
        tgs = _lt(g, p, c)
        for j in range(3):
            o = (k*3+j)*4
            if j < len(tgs):
                q = tgs[j]
                sl[o:o+4] = [1.0, q.hp/max(1,q.maxHp), len(q.hand or []), float(q.seat)]
    return np.concatenate([base, gd, sl]).astype(np.float32)

rows = []
for gi in range(1500):
    rng = random.Random(20261127*1000+gi)
    base_ai = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base_ai, mode='normal'); g.recorder=None
    og = base_ai.use_phase_action
    def u_phase(game, p):
        if p.identity != 'zhu': return og(game,p)
        if not (getattr(p,'hand',[]) or []): return og(game,p)
        cards = act_choices(p)
        if not cards: return og(game,p)
        for c in cards:
            if c.name in SINGLE_TGT_NAMES:
                tgs = _lt(game,p,c)
                if len(tgs)>=2:
                    hl = pick_l1(game,p,tgs)
                    if hl is not None:
                        b = seq_encode(game,p,1)[0]
                        gd = feats_global(game,p)
                        s525 = np.zeros(11*6); 
                        for k2,c2 in enumerate(cards[:11]):
                            s525[k2*6:(k2+1)*6] = feats_slot(game,p,c2)
                        rows.append((np.concatenate([b,gd,s525]).astype(np.float32),
                                     enc591(game,p,cards),
                                     0.0 if id(hl)==id(tgs[0]) else 1.0))
                    return False
        return og(game,p)
    base_ai.use_phase_action=u_phase; g.strat=base_ai
    g.run_full_game(max_rounds=100)

print(f"有效点 N={len(rows)}  多数类={100*max(np.mean([r[2] for r in rows]),1-np.mean([r[2] for r in rows])):.1f}%")
X525 = np.array([r[0] for r in rows]); X591 = np.array([r[1] for r in rows])
y = np.array([r[2] for r in rows], dtype=np.float32)
LEAK = [451+8+k*6+2 for k in range(11)]
X524 = X525.copy(); X524[:, LEAK] = 0.0

class MLP(nn.Module):
    def __init__(s, d):
        super().__init__(); s.net = nn.Sequential(nn.Linear(d,128), nn.ReLU(), nn.Linear(128,64), nn.ReLU(), nn.Linear(64,1))
        for m in s.net.modules():
            if isinstance(m, nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(s,x): return s.net(x)

def cv(X, yy, K=5, iters=600, seed=31):
    n=len(X); perm=np.random.RandomState(seed).permutation(n); fs=n//K; acc=[]; maj=[]
    for fi in range(K):
        ho=perm[fi*fs:(fi+1)*fs]; tr=np.concatenate([perm[:fi*fs],perm[(fi+1)*fs:]])
        m=float((yy[tr]>0.5).mean()); maj.append(max(m,1-m))
        net=MLP(X.shape[1]); opt=torch.optim.Adam(net.parameters(), lr=1e-3)
        Xtr=torch.from_numpy(X[tr]); ytr=torch.from_numpy(yy[tr]).unsqueeze(1)
        for it in range(iters):
            idx=np.random.RandomState(fi*100+it).choice(len(tr),256,replace=True)
            loss=F.binary_cross_entropy_with_logits(net(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): ph=net(torch.from_numpy(X[ho])).sigmoid().numpy().ravel()
        acc.append(float(((ph>0.5)==(yy[ho]>0.5)).mean()))
    return 100*np.mean(acc), 100*np.std(acc), 100*np.mean(maj)

def permcv(X, yy, reps=2):
    o=[]
    for r in range(reps):
        yp=yy.copy(); np.random.RandomState(900+r).shuffle(yp); o.append(cv(X,yp)[0])
    return float(np.mean(o))

print(f"{'编码':22s} {'CV acc':>8s} {'多数类':>8s} {'置换':>8s}")
for nm, X in (('E451 (451维)', X525[:, :451]),
              ('E525 (交付,含泄漏)', X525),
              ('E524 (删泄漏维)', X524),
              ('E591 (按目标位4维)', X591)):
    a,s,mj = cv(X,y); p = permcv(X,y)
    print(f"{nm:22s} {a:7.1f}% {mj:7.1f}% {p:7.1f}%   (sd {s:.1f})")
