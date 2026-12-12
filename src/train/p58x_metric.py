# -*- coding: utf-8 -*-
"""P58x：证伪「胜数组一致 = 行为等价」
若 B（tgs0）与 C（规则L1）的胜数组一致数也很高，则该指标无鉴别力。"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student
from p55c_awr import eval_arm_aggr

X, Yc, J = build_train(20261127, n=1500)
net, jacc, *_ = train_student(X, Yc, J, 20261127, steps=2000)
print(f"学生 j_acc={100*jacc:.1f}%")

print("\n=== 胜数组一致数（P58 件A 用的就是这个量）===")
for sdb, nm in ((20261127,'s1'),):
    wA,_ = eval_arm_aggr(sdb, net, 'A', n=1000)
    wB,_ = eval_arm_aggr(sdb, net, 'B', n=1000)
    wC,_ = eval_arm_aggr(sdb, net, 'C', n=1000)
    print(f"  [{nm}] A={100*sum(wA)/1000:.1f}% B={100*sum(wB)/1000:.1f}% C={100*sum(wC)/1000:.1f}%")
    print(f"    A vs C 胜数组一致 = {sum(1 for a,c in zip(wA,wC) if a==c)}/1000  (P58 报 1000)")
    print(f"    B vs C 胜数组一致 = {sum(1 for b,c in zip(wB,wC) if b==c)}/1000  ← B 与 C 是不同策略！")
    print(f"    A vs B 胜数组一致 = {sum(1 for a,b in zip(wA,wB) if a==b)}/1000")
    print()
    print(f"  两臂胜率基线：B=36.6%、C=40.1%，若两策略独立，")
    print(f"  期望一致率 ≈ p1*p2 + (1-p1)*(1-p2) = {0.366*0.401+0.634*0.599:.3f} → {100*(0.366*0.401+0.634*0.599):.1f}%")
    print(f"  即「无关联的随机一致」就有 ~77%，再叠加同牌同对手的相关性 → 极易接近 100%")
