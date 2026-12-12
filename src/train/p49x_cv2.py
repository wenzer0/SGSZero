# -*- coding: utf-8 -*-
"""P49x-CV2：修正缩放 + 阳性对照。"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p49_target import pick_one, enemies
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

X, S, Y1, Y4, YF = [], [], [], [], []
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
        X.append(seq_encode(game, p, 1)[0]); Y1.append(enok.index(t1)); Y4.append(enok.index(t4))
        YF.append(int(p.hp >= p.maxHp))
        # 阳性对照特征：目标血量/手牌 + 自己 hp
        S.append([enok[0].hp, enok[1].hp, len(enok[0].hand or []), len(enok[1].hand or []),
                  p.hp, p.maxHp])
        return False
    base.use_phase_action = u_phase; g.strat = base
    g.run_full_game(max_rounds=100)

X = np.array(X, dtype=np.float64); S = np.array(S, dtype=np.float64)
Y1 = np.array(Y1); Y4 = np.array(Y4); YF = np.array(YF)
print(f"样本 N={len(X)}  451维 d={X.shape[1]}  阳性特征 d={S.shape[1]}")

def ridge_cv(Xm, y, lam=30.0, K=5, seed=7):
    n, d = Xm.shape; nc = int(y.max())+1
    idx = np.arange(n); np.random.RandomState(seed).shuffle(idx)
    folds = np.array_split(idx, K); acc = []
    for k in range(K):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(K) if j != k])
        A1 = np.hstack([Xm[tr], np.ones((len(tr), 1))]); A2 = np.hstack([Xm[te], np.ones((len(te), 1))])
        Ytr = np.zeros((len(tr), nc)); Ytr[np.arange(len(tr)), y[tr]] = 1.0
        A = A1.T@A1 + lam*np.eye(d+1); A[-1, -1] -= lam
        W = np.linalg.solve(A, A1.T@Ytr)
        acc.append(float((np.argmax(A2@W, axis=1) == y[te]).mean()))
    return 100*np.mean(acc)

def perm(Xm, y, reps=5):
    rng = np.random.RandomState(99); o = []
    for _ in range(reps):
        yp = y.copy(); rng.shuffle(yp); o.append(ridge_cv(Xm, yp))
    return float(np.mean(o)), float(np.std(o))

maj1 = 100*max((Y1==0).mean(), (Y1==1).mean())
maj4 = 100*max((Y4==0).mean(), (Y4==1).mean())
majF = 100*max(YF.mean(), 1-YF.mean())
print()
print(f"{'标签':14s} {'451维CV':>9s} {'置换基线':>12s} {'超出':>8s} {'多数类':>8s} | {'451+阳性':>9s} {'超出置换':>9s}")
for nm, y, maj in (('T2 L1目标', Y1, maj1), ('T3 L4目标', Y4, maj4), ('T1 是否满血', YF, majF)):
    a = ridge_cv(X, y); pb, ps = perm(X, y)
    ap = ridge_cv(np.hstack([X, S]), y); ppb, pps = perm(np.hstack([X, S]), y)
    print(f"{nm:14s} {a:8.1f}% {pb:7.1f}%±{ps:4.1f} {a-pb:+7.1f}pt {maj:7.1f}% | "
          f"{ap:8.1f}% {ap-ppb:+8.1f}pt")
print()
print(f"[阳性对照单独] 仅 6 维目标血量/手牌 → L1目标 CV={ridge_cv(S,Y1):.1f}%")
print("判据：451维 超出置换 <3pt → 该标签不可由当前表示学到；阳性对照 CV ≥95% → 量具有效。")
