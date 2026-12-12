# -*- coding: utf-8 -*-
"""P53x-7：信号被淹没？同标签同网络，只换输入子集。"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from p53x_fix import build
from p53b_distill import Net624

X, Y = build(20261127, 2000)
print(f"N={len(X)}")

def train_sub(Xs, Y, seed=20261127, steps=3000):
    d = Xs.shape[1]
    net = nn.Sequential(nn.Linear(d,256), nn.ReLU(), nn.Linear(256,256), nn.ReLU(), nn.Linear(256,45))
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(Xs); n=len(Xs)
    for it in range(steps):
        idx = np.random.RandomState(seed*3+it).choice(n,256,replace=True)
        q = net(Xt[idx])
        v = torch.from_numpy(Y[idx,:12]) > -1e8
        loss = F.cross_entropy(q[:,:12]*v.float(), torch.from_numpy(Y[idx,:12].argmax(1))) \
             + F.mse_loss(q[:,12:45], torch.from_numpy(Y[idx,12:45]))
        opt.zero_grad(); loss.backward(); opt.step()
    return net

def fit_rate(net, Xs, Y):
    with torch.no_grad(): q = net(torch.from_numpy(Xs)).numpy()
    ok=0; tot=0; jd=collections.Counter()
    for i in range(len(Y)):
        nz = np.nonzero(Y[i,12:45]>0.5)[0]
        if len(nz)!=1: continue
        jt = nz[0]%3; jd[jt]+=1
        if int(np.argmax(q[i,12:15]))==jt: ok+=1
        tot+=1
    return 100*ok/max(1,tot), 100*max(jd.values())/max(1,tot), dict(jd)

print("\n训练各输入子集（同一标签，只换输入）：")
for nm, Xs in (('全 624 维', X),
               ('仅 全局8+槽0(459:474) = 23维', X[:, np.r_[451:459, 459:474]]),
               ('仅 槽0 15维', X[:, 459:474]),
               ('仅 451 手牌', X[:, :451])):
    net = train_sub(Xs, Y)
    acc, maj, jd = fit_rate(net, Xs, Y)
    print(f"  {nm:32s} 训练集 j 复现={acc:5.1f}%  多数类={maj:4.1f}%  增益={acc-maj:+5.1f}pt  j_true={jd}", flush=True)
