# -*- coding: utf-8 -*-
"""P55x-3：修好「就地修改」后的正确 MC-AWR。
修法：NetAWR 深拷贝 base 的 enc/policy；awr_micro 返回深拷贝。
其余超参与 P55 完全一致（125 步、lr 1e-4、smooth_l1、A 标准化）。
"""
import os, sys, copy, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from p54b_repro import build_train, train_student, TRAIN_SEEDS, EVAL_SEEDS, Net624
from p55c_awr import eval_arm_aggr, collect_selfplay
from math import comb
from statistics import NormalDist

class NetAWR2(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.enc = copy.deepcopy(base.enc)      # ← 深拷贝
        self.policy = copy.deepcopy(base.policy)  # ← 深拷贝
        self.value = nn.Linear(256, 1)
        nn.init.zeros_(self.value.weight); nn.init.zeros_(self.value.bias)
    def forward(self, x, head='policy'):
        h = self.enc(x)
        return self.value(h) if head == 'value' else self.policy(h)

def awr_micro2(net, data, steps=125, lr=1e-4, seed=2026):
    nw = NetAWR2(net)
    opt = torch.optim.Adam(nw.parameters(), lr=lr)
    Xs = np.array([d[0] for d in data]).astype(np.float32)
    Js = np.array([d[1] for d in data], dtype=np.int64)
    Gs = np.array([d[2] for d in data], dtype=np.float32)
    n = len(data); rng = __import__('random').Random(seed)
    for it in range(steps):
        idx = rng.sample(range(n), min(128, n))
        x = torch.from_numpy(Xs[idx]); j = torch.from_numpy(Js[idx])
        G = torch.tensor(Gs[idx], dtype=torch.float32)
        V = nw(x, head='value')[:, 0]
        lv = F.smooth_l1_loss(V, G.detach())
        A = G - V.detach()
        Az = (A - A.mean())/(A.std()+1e-8) if A.std() > 1e-6 else torch.zeros_like(A)
        q = nw(x, head='policy')[:, 12:15]
        lp = F.cross_entropy(q, j, reduction='none')
        loss = lv + (-(Az.detach()*lp).mean())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(nw.parameters(), 10.0); opt.step()
    out = Net624()
    out.enc = copy.deepcopy(nw.enc)      # ← 深拷贝
    out.policy = copy.deepcopy(nw.policy)
    return out

def mcn(b,c):
    n=b+c
    if n==0: return 1.0
    if n>300:
        from math import erfc, sqrt
        d=abs(b-c)-1.0; return min(1.0, erfc(sqrt(d*d/n/2.0)))
    pg=sum(comb(n,k)*0.5**n for k in range(b,n+1)); pl=sum(comb(n,k)*0.5**n for k in range(0,b+1))
    return min(1.0, 2*min(pg,pl))
def cmp(wa, wb, seed=9900):
    n=len(wa); d=[x-y for x,y in zip(wa,wb)]
    import random as _r; rng=_r.Random(seed)
    bs=sorted(sum(rng.choice(d) for _ in d)/n for _ in range(4000))
    c11=sum(1 for x,y in zip(wa,wb) if x==1 and y==1)
    c10=sum(1 for x,y in zip(wa,wb) if x==1 and y==0)
    c01=sum(1 for x,y in zip(wa,wb) if x==0 and y==1)
    c00=n-c11-c10-c01
    return 100.0*(sum(wa)-sum(wb))/n, (100*bs[50],100*bs[3950]), (c11,c10,c01,c00), mcn(c10,c01)

X, Yc, J = build_train(20261127, n=3000)
ANCHOR = {20261127: 40.1, 20281127: 38.2}
print(f"训练 N={len(X)}")
res=[]
for ts in TRAIN_SEEDS:
    net, jacc, *_ = train_student(X, Yc, J, ts, steps=3000)
    print(f"\n=== 训练种子 {ts} (j_acc={100*jacc:.1f}%) ===", flush=True)
    for sdb, nm in ((20261127,'s1'),(20281127,'s2')):
        # 关键：每次重新评估【未被污染】的学生
        wA0,_ = eval_arm_aggr(sdb, net, 'A', n=1000)
        wB0,_ = eval_arm_aggr(sdb, net, 'B', n=1000)
        wC0,_ = eval_arm_aggr(sdb, net, 'C', n=1000)
        data = collect_selfplay(sdb, net, n_games=60)
        net_a = awr_micro2(net, data, steps=125, seed=ts)
        wAp,_ = eval_arm_aggr(sdb, net_a, 'A', n=1000)
        wBp,_ = eval_arm_aggr(sdb, net_a, 'B', n=1000)
        wCp,_ = eval_arm_aggr(sdb, net_a, 'C', n=1000)
        # 验证学生未被污染
        wA0b,_ = eval_arm_aggr(sdb, net, 'A', n=1000)
        pAB=cmp(wAp,wBp,9901); pAC=cmp(wAp,wCp,9902); pA0=cmp(wAp,wA0,9903)
        anchor=ANCHOR[sdb]
        ok = (100*sum(wAp)/1000 >= anchor+2.0) and (pAC[1][0] > 0) and (pAC[0] >= 2.0)
        print(f"  {nm}: 学生A={100*sum(wA0)/1000:.1f}% (复评 {100*sum(wA0b)/1000:.1f}%, 未被污染={sum(wA0)==sum(wA0b)})"
              f" A'={100*sum(wAp)/1000:.1f}% B'={100*sum(wBp)/1000:.1f}%"
              f" A'−B={pAB[0]:+.1f} CI[{pAB[1][0]:+.1f},{pAB[1][1]:+.1f}] 2×2{pAB[2]} p={pAB[3]:.2e}"
              f" | A'−C={pAC[0]:+.1f} CI[{pAC[1][0]:+.1f},{pAC[1][1]:+.1f}]"
              f" | A'−A={pA0[0]:+.1f} 锚={anchor}% 判据={'通过' if ok else '未达'}", flush=True)
        res.append(dict(ts=ts,nm=nm,A0=100*sum(wA0)/1000,Ap=100*sum(wAp)/1000,
                        Bp=100*sum(wBp)/1000,AB=pAB[0],ABlo=pAB[1][0],ABhi=pAB[1][1],
                        AC=pAC[0],A0d=pA0[0],p=pAB[3],ok=ok))
json.dump(res, open('data_rl/p55x_fix.json','w'), ensure_ascii=False, indent=1)
