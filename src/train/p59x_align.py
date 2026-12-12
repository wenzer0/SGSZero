# -*- coding: utf-8 -*-
"""P59x：act_agree 的 zip 对齐是否有效？
若两臂对局长短不同，zip 会按「第 i 个决策点」硬配，但那些不是同一个局面。"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student
from p59_actlevel import eval_action_jseq, act_agree, SEED_SC

X, Yc, J = build_train(SEED_SC, n=1200)
X, Yc, J = X[:4000], Yc[:4000], J[:4000]
net, jacc, *_ = train_student(X, Yc, J, SEED_SC, steps=1500)
print(f"学生 j_acc={100*jacc:.1f}%")

wA, jA = eval_action_jseq(SEED_SC, net, 'A', n=120)
wB, jB = eval_action_jseq(SEED_SC, net, 'B', n=120)
wC, jC = eval_action_jseq(SEED_SC, net, 'C', n=120)

print("\n=== ① 每局决策点数分布（两臂是否等长）===")
def lens(j): return [len(x) for x in j]
la, lb, lc = lens(jA), lens(jB), lens(jC)
print(f"  A: 总决策点={sum(la)}  每局均值={np.mean(la):.1f}  范围=[{min(la)},{max(la)}]")
print(f"  B: 总决策点={sum(lb)}  每局均值={np.mean(lb):.1f}  范围=[{min(lb)},{max(lb)}]")
print(f"  C: 总决策点={sum(lc)}  每局均值={np.mean(lc):.1f}  范围=[{min(lc)},{max(lc)}]")
same_len_AB = sum(1 for a,b in zip(la,lb) if a==b)
same_len_AC = sum(1 for a,c in zip(la,lc) if a==c)
print(f"  局级等长: A vs B {same_len_AB}/{len(la)}   A vs C {same_len_AC}/{len(la)}")
print(f"  → 不等长的局里，zip 配对的是「不同局面下的第 i 个决策」")

print("\n=== ② 只看等长局的一致率（严格口径）===")
def agree_strict(j1, j2):
    tot = agr = 0; n_eq = 0
    for s1, s2 in zip(j1, j2):
        if len(s1) != len(s2): continue
        n_eq += 1
        for u, v in zip(s1, s2):
            tot += 1
            if u == v: agr += 1
    return agr, tot, n_eq
for nm, j1, j2 in (('A vs C', jA, jC), ('B vs C', jB, jC)):
    a, t, ne = agree_strict(j1, j2)
    print(f"  {nm}: {a}/{t} = {100*a/max(1,t):.1f}%   (等长局 {ne}/{len(j1)})")

print("\n=== ③ 交付原版 act_agree（含不等长局）===")
for nm, j1, j2 in (('A vs C', jA, jC), ('B vs C', jB, jC)):
    r, agr, tot = act_agree(j1, j2)
    print(f"  {nm}: rate={r:.1f}%  agr={agr}  tot={tot}")
