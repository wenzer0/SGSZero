# -*- coding: utf-8 -*-
"""P51x：用交付自己的 encode624 数据，隔离槽0目标位特征测可学性"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from p51_ab import collect_real, MLP, fit_cv

rows = collect_real(20261127, n_games=200)
print(f"样本 N={len(rows)}")
X = np.array([r[0] for r in rows])
y = []
for _, tgs, g, p, c in rows:
    en = [q for q in g.alive_players() if q.identity != 'zhu']
    tag = {id(q) for q in tgs}
    eo = [q for q in en if id(q) in tag]
    if not eo: y.append(0.0); continue
    hl = min(eo, key=lambda q: (q.hp, q.seat))
    y.append(0.0 if id(hl)==id(tgs[0]) else 1.0)
y = np.array(y, dtype=np.float32)
print(f"y==0 比例={100*(y==0).mean():.1f}%  维度={X.shape[1]}")
print(f"槽0目标位特征(459:474) 非零行数={int((np.abs(X[:,459:474]).sum(1)>0).sum())}")
print(f"槽0 前3行样本:\n{np.round(X[:3,459:474],2)}")

def cv(Xm, yy, K=5, iters=1500, seed=41):
    n=len(Xm); perm=np.random.RandomState(seed).permutation(n); fs=n//K; acc=[]
    for fi in range(K):
        ho=perm[fi*fs:(fi+1)*fs]; tr=np.concatenate([perm[:fi*fs],perm[(fi+1)*fs:]])
        m=MLP(Xm.shape[1]); opt=torch.optim.Adam(m.parameters(), lr=1e-3)
        Xtr=torch.from_numpy(Xm[tr]); ytr=torch.from_numpy(yy[tr]).unsqueeze(1)
        for it in range(iters):
            idx=np.random.RandomState(fi*100+it).choice(len(tr),256,replace=True)
            loss=F.binary_cross_entropy_with_logits(m(Xtr[idx]), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): ph=m(torch.from_numpy(Xm[ho])).sigmoid().numpy().ravel()
        acc.append(float(((ph>0.5)==(yy[ho]>0.5)).mean()))
    return 100*np.mean(acc), 100*np.std(acc)

maj = 100*max((y==0).mean(), (y==1).mean())
print(f"\n多数类 = {maj:.1f}%")
for nm, Xm, it in (('槽0 目标位 15 维', X[:,459:474], 1500),
                   ('全局8+槽0 23 维', X[:,np.r_[451:459,459:474]], 1500),
                   ('全 624 维', X, 1500),
                   ('全 624 维(交付配置400)', X, 400)):
    a,s = cv(Xm, y, iters=it); print(f"  {nm:22s} CV={a:.1f}% (sd {s:.1f})")
