# -*- coding: utf-8 -*-
"""P51x：验证件A 标签与特征是否错位（标签在对局结束后读 hp，特征在决策时读 hp）"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

rows = []
for gi in range(200):
    sd = 20261127*1000 + gi + 10000
    rng = random.Random(sd)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
    og = base.use_phase_action
    def u(game,p):
        if p.identity != 'zhu': return og(game,p)
        cards = act_choices(p)
        if not cards: return og(game,p)
        for c in cards:
            if c.name in ('sha','juedou','guohe','shunshou'):
                tgs = _lt(game,p,c)
                if len(tgs) >= 2:
                    en = [q for q in game.alive_players() if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    eo = [q for q in en if id(q) in tag]
                    hl_now = min(eo, key=lambda q:(q.hp,q.seat))
                    y_now = 0.0 if id(hl_now)==id(tgs[0]) else 1.0
                    hp_now = [q.hp for q in tgs]
                    rows.append((encode624(game,p,cards,c), tgs, g, hp_now, y_now))
                    break
        return og(game,p)
    base.use_phase_action=u; g.strat=base
    g.run_full_game(max_rounds=100)

print(f"样本 N={len(rows)}")
# 交付口径：对局结束后再算标签
y_late = []
hp_late = []
for _, tgs, g, hp_now, y_now in rows:
    en = [q for q in g.alive_players() if q.identity != 'zhu']
    tag = {id(q) for q in tgs}
    eo = [q for q in en if id(q) in tag]
    if not eo: y_late.append(0.0); hp_late.append(hp_now); continue
    hl = min(eo, key=lambda q:(q.hp,q.seat))
    y_late.append(0.0 if id(hl)==id(tgs[0]) else 1.0)
    hp_late.append([q.hp for q in tgs])
y_now = np.array([r[4] for r in rows]); y_late = np.array(y_late)
print(f"  决策时标签 y==0 比例 = {100*(y_now==0).mean():.1f}%")
print(f"  结束后标签 y==0 比例 = {100*(y_late==0).mean():.1f}%")
print(f"  两者一致率 = {100*(y_now==y_late).mean():.1f}%   → 不一致 {int((y_now!=y_late).sum())}/{len(y_now)}")
same_hp = sum(1 for (_,_,_,hn,yl),hl in zip(rows,hp_late) if hn==hl)
print(f"  决策时 hp 与结束后 hp 完全相同的样本 = {100*same_hp/len(rows):.1f}%")
print(f"  前 5 例 [决策时hp] -> [结束后hp]:")
for i in range(5):
    print(f"    {rows[i][3]} -> {hp_late[i]}  (y_now={rows[i][4]:.0f} y_late={y_late[i]:.0f})")
# 用决策时标签重算 CV
from p51_ab import MLP
import torch, torch.nn.functional as F
X = np.array([r[0] for r in rows])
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
maj_now = 100*max((y_now==0).mean(),(y_now==1).mean())
print(f"\n  用【决策时标签】重算：多数类={maj_now:.1f}%")
for nm,Xm in (('槽0 目标位 15 维',X[:,459:474]),('全 624 维',X)):
    a,s = cv(Xm, y_now); print(f"    {nm:18s} CV={a:.1f}% (sd {s:.1f})")
