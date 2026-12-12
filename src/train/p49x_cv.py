# -*- coding: utf-8 -*-
"""P49x-CV：451 维 → 目标标签的可学性（5 折 CV，ridge 闭式解，置换基线）。"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p49_target import pick_one, enemies
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

X, Y1, Y4, YF, EQ = [], [], [], [], []
for gi in range(500):
    rng = random.Random(20261127*1000 + gi)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder = None
    og = base.use_phase_action
    def u_phase(game, p):
        if p.identity != 'zhu': return og(game, p)
        if not (getattr(p, 'hand', []) or []): return og(game, p)
        cards = act_choices(p)
        if not cards: return og(game, p)
        en = enemies(game, p)
        cands = [c for c in cards if len([q for q in _lt(game, p, c) if q in en]) >= 2]
        if not cands: return False
        c = cands[0]; tgs = _lt(game, p, c)
        t1 = pick_one(game, p, 'L1', tgs); t4 = pick_one(game, p, 'L4', tgs)
        if t1 is None or t4 is None: return False
        enok = [q for q in tgs if q in en]
        s = seq_encode(game, p, 1)[0]
        X.append(s); Y1.append(enok.index(t1)); Y4.append(enok.index(t4))
        YF.append(int(p.hp >= p.maxHp))
        EQ.append(int(len({q.hp for q in enok}) == 1))
        return False
    base.use_phase_action = u_phase; g.strat = base
    g.run_full_game(max_rounds=100)

X = np.array(X, dtype=np.float64); Y1 = np.array(Y1); Y4 = np.array(Y4)
YF = np.array(YF); EQ = np.array(EQ)
print(f"样本 N={len(X)} 维度 d={X.shape[1]}")
print(f"两个合法目标 hp 相等的比例 = {100*EQ.mean():.1f}%   (相等时 L1 退化为座位序)")
print(f"满血比例 = {100*YF.mean():.1f}%   L1 取目标0 比例 = {100*(Y1==0).mean():.1f}%  L4 取目标0 = {100*(Y4==0).mean():.1f}%")
print()

def ridge_cv(X, y, lam=30.0, K=5, seed=7):
    n, d = X.shape; nc = int(y.max())+1
    idx = np.arange(n); np.random.RandomState(seed).shuffle(idx)
    folds = np.array_split(idx, K); acc = []
    for k in range(K):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(K) if j != k])
        Xtr = np.hstack([X[tr], np.ones((len(tr), 1))]); Xte = np.hstack([X[te], np.ones((len(te), 1))])
        Ytr = np.zeros((len(tr), nc)); Ytr[np.arange(len(tr)), y[tr]] = 1.0
        A = Xtr.T@Xtr + lam*np.eye(d+1); A[-1, -1] -= lam
        W = np.linalg.solve(A, Xtr.T@Ytr)
        pred = np.argmax(Xte@W, axis=1)
        acc.append((pred == y[te]).mean())
    return 100*np.mean(acc)

def perm_base(X, y, reps=5, **kw):
    rng = np.random.RandomState(99); out = []
    for _ in range(reps):
        yp = y.copy(); rng.shuffle(yp)
        out.append(ridge_cv(X, yp, **kw))
    return 100*np.mean(out), 100*np.std(out)

for nm, y, base in (('T2 L1目标', Y1, 50.0), ('T3 L4目标', Y4, 50.0), ('T1 是否满血', YF, 100*YF.mean())):
    a = ridge_cv(X, y)
    pb, ps = perm_base(X, y)
    print(f"[{nm}] 5折CV准确率={a:.1f}%  置换基线={pb:.1f}%±{ps:.1f}  "
          f"超出置换={a-pb:+.1f}pt  多数类基线={base:.1f}%")

# 消融：只用「是否存在某牌型」这种粗特征
Xc = (X.reshape(len(X), 11, 41).sum(axis=1))[:, :32]
print()
print(f"[对照] 32 维牌型存在性特征 → L1目标 CV={ridge_cv(Xc, Y1):.1f}%  "
      f"置换={perm_base(Xc, Y1)[0]:.1f}%")
