# -*- coding: utf-8 -*-
"""P53x-9：目标头损失 —— 33维MSE回归 vs 槽0三选一CE（含类别权重）。
槽位已修正（标签写12:15、推理读12:15）。"""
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
from p53b_distill import full_mask
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from p53x_ms import build, eval_arm, cmp

X, Y = build(20261127, 3000)
j_lab = np.array([int(np.nonzero(Y[i,12:15]>0.5)[0][0]) if (Y[i,12:15]>0.5).sum()==1 else 0 for i in range(len(Y))])
print(f"N={len(X)}  标签分布 位0={100*(j_lab==0).mean():.1f}% 位1={100*(j_lab==1).mean():.1f}% 位2={100*(j_lab==2).mean():.1f}%", flush=True)

def train_ce(X, yj, seed, steps=3000, weight=None):
    torch.manual_seed(seed); np.random.seed(seed % (2**31))
    net = nn.Sequential(nn.Linear(624,256), nn.ReLU(), nn.Linear(256,256), nn.ReLU(), nn.Linear(256,45))
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X); n=len(X)
    w = None if weight is None else torch.tensor(weight, dtype=torch.float32)
    for it in range(steps):
        idx = np.random.RandomState(seed%40000*1000+it).choice(n,256,replace=True)
        q = net(Xt[idx])
        v = torch.from_numpy(Y[idx,:12]) > -1e8
        lc = F.cross_entropy(q[:,:12]*v.float(), torch.from_numpy(Y[idx,:12].argmax(1)))
        lt = F.cross_entropy(q[:,12:15], torch.from_numpy(yj[idx]).long(), weight=w)
        loss = lc + lt
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.0); opt.step()
    return net

def jrep(net, X, yj):
    with torch.no_grad(): q = net(torch.from_numpy(X)).numpy()
    pred = np.argmax(q[:,12:15], axis=1)
    rec1 = (pred[yj==1]==1).mean() if (yj==1).sum()>0 else 0
    return 100*(pred==yj).mean(), 100*rec1, 100*(pred==1).mean()

for tag, w in (('CE 无权重', None), ('CE 类权重[1,5.4,1]', [1.0, 5.4, 1.0])):
    net = train_ce(X, j_lab, 20261127, steps=3000, weight=w)
    acc, rec1, p1 = jrep(net, X[:3000], j_lab[:3000])
    print(f"\n=== {tag}: 训练集 j 准确={acc:.1f}% 位1召回={rec1:.1f}% 位1输出率={p1:.1f}% (教师15.7%) ===", flush=True)
    for sdb,nm in ((20261127,'s1'),(20281127,'s2')):
        wA, jdA = eval_arm(sdb,net,'A'); wB,_ = eval_arm(sdb,net,'B')
        wC,_ = eval_arm(sdb,net,'C'); wAz,_ = eval_arm(sdb,net,'Az')
        s = sum(jdA.values())
        print(f"  {nm}: A={100*sum(wA)/1000:.1f}% B={100*sum(wB)/1000:.1f}% C={100*sum(wC)/1000:.1f}% Az={100*sum(wAz)/1000:.1f}%  "
              f"eval位1={100*jdA.get(1,0)/max(1,s):.1f}%", flush=True)
        cmp(f'{tag} {nm} A-vs-B', wA, wB, 8100)
        cmp(f'{tag} {nm} A-vs-C', wA, wC, 8200)
