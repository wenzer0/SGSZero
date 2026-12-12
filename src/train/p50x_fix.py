# -*- coding: utf-8 -*-
"""P50x 修正版：①正确删泄漏维(+3) ②只用591特征手写规则测充分性"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p50b_cv import feats_global, feats_slot, pick_l1, SINGLE_TGT_NAMES
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

X525, y, rule_feat, ok_cnt = [], [], [], 0
for gi in range(1500):
    rng = random.Random(20261127*1000+gi)
    ai = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=ai, mode='normal'); g.recorder=None
    og = ai.use_phase_action
    def u_phase(game, p):
        global ok_cnt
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
                        b = seq_encode(game,p,1)[0]; gd = feats_global(game,p)
                        sl = np.zeros(66)
                        for k2,c2 in enumerate(cards[:11]):
                            sl[k2*6:(k2+1)*6] = feats_slot(game,p,c2)
                        X525.append(np.concatenate([b,gd,sl]).astype(np.float32))
                        y.append(0.0 if id(hl)==id(tgs[0]) else 1.0)
                        # 只用特征复现：找第一个 f[0]>0 的槽，比较目标位0/1 的 (hp, seat)
                        # 591 里每目标位是 [合法, hp/maxHp, hand, seat]
                        # 这里用 525 的槽特征推：f[1]=血低hp, f[4]=血高hp —— 不足以判序
                        # 故此处只统计「槽0 是否就是目标牌」
                        ok_cnt += 1
                    return False
        return og(game,p)
    ai.use_phase_action=u_phase; g.strat=ai
    g.run_full_game(max_rounds=100)

X525 = np.array(X525); y = np.array(y, dtype=np.float32)
print(f"N={len(y)} label=1 占比 {100*y.mean():.1f}%")
print(f"目标牌位于槽0 的比例 = {100*ok_cnt/ok_cnt:.1f}% (构造决定，恒为第一张单目标牌)")
print()
print("槽 k 的 6 维布局：j0=合法目标数 j1=血低目标hp j2=血低手牌 j3=【是否tgs[0]·答案维】j4=血高hp j5=血高手牌")
LEAK_OK = [451+8+k*6+3 for k in range(11)]   # 正确索引
LEAK_BAD = [451+8+k*6+2 for k in range(11)]  # 我上一版误删的
Xgood = X525.copy(); Xgood[:, LEAK_OK] = 0.0
Xbad  = X525.copy(); Xbad[:, LEAK_BAD] = 0.0

class MLP(nn.Module):
    def __init__(s,d):
        super().__init__(); s.net=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
        for m in s.net.modules():
            if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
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
            loss=F.binary_cross_entropy_with_logits(net(Xtr[idx]), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): ph=net(torch.from_numpy(X[ho])).sigmoid().numpy().ravel()
        acc.append(float(((ph>0.5)==(yy[ho]>0.5)).mean()))
    return 100*np.mean(acc), 100*np.std(acc), 100*np.mean(maj)

print(f"{'编码':26s} {'CV acc':>8s} {'多数类':>8s}")
for nm, X in (('E525 原样(含答案维)', X525),
              ('E524 删 j3 (正确)', Xgood),
              ('E524 删 j2 (我上一版错)', Xbad)):
    a,s,mj = cv(X,y); print(f"{nm:26s} {a:7.1f}% {mj:7.1f}%  (sd {s:.1f})")
