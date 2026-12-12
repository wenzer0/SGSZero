# -*- coding: utf-8 -*-
"""P52x：同数据同 MLP 复跑各子集 CV，并测槽0 置零对照。"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from p51_ab import collect_real, MLP

rows = collect_real(20261127, n_games=200)
X = np.array([r[0] for r in rows], dtype=np.float32)
y = np.array([r[1] for r in rows], dtype=np.float32)
print(f"N={len(y)}  d={X.shape[1]}  多数类={100*max((y==0).mean(),(y==1).mean()):.1f}%")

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

print(f"\n{'子集':26s} {'CV':>7s} {'sd':>5s}")
for nm, Xm in (('451 仅手牌', X[:, :451]),
               ('全局 8 (451:459)', X[:, 451:459]),
               ('槽0 目标位 (459:474)', X[:, 459:474]),
               ('槽1-10 (474:624)', X[:, 474:624]),
               ('全 624', X)):
    a,s = cv(Xm, y); print(f"{nm:26s} {a:6.1f}% {s:5.1f}")

# 槽0 置零对照
Xz = X.copy(); Xz[:, 459:474] = 0.0
a,s = cv(Xz, y); print(f"{'624 槽0 整块置零':26s} {a:6.1f}% {s:5.1f}")

# 只置零槽1-10（反向对照）
Xz2 = X.copy(); Xz2[:, 474:624] = 0.0
a,s = cv(Xz2, y); print(f"{'624 槽1-10 整块置零':26s} {a:6.1f}% {s:5.1f}")

# 置换对照（shuffle 原标签）
yp = y.copy(); np.random.RandomState(900).shuffle(yp)
a,s = cv(X, yp); print(f"{'624 + shuffle 原标签':26s} {a:6.1f}% {s:5.1f}  (多数类 {100*max((yp==0).mean(),(yp==1).mean()):.1f}%)")
