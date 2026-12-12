# -*- coding: utf-8 -*-
"""P54x-2：A 与 C 是否逐局完全相同？（A−C=+0.0 CI[0,0] 的签名）"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, eval_arm, TRAIN_SEEDS

X, Yc, J = build_train(20261127, n=1500)
net, jacc, jrec, jout = train_student(X, Yc, J, 20261127, steps=3000)
print(f"j_acc={100*jacc:.1f}% 位1输出={100*jout:.1f}%")

for sdb, nm in ((20261127, 's1'),):
    wA, j1c, tdc = eval_arm(sdb, net, 'A', n=300)
    wC, _, _ = eval_arm(sdb, net, 'C', n=300)
    wB, _, _ = eval_arm(sdb, net, 'B', n=300)
    wAz, _, _ = eval_arm(sdb, net, 'Az', n=300)
    sameAC = sum(1 for a, c in zip(wA, wC) if a == c)
    sameAB = sum(1 for a, b in zip(wA, wB) if a == b)
    print(f"\n[{nm}] N=300")
    print(f"  A={100*sum(wA)/300:.1f}% B={100*sum(wB)/300:.1f}% C={100*sum(wC)/300:.1f}% Az={100*sum(wAz)/300:.1f}%")
    print(f"  A 与 C 逐局相同数 = {sameAC}/300 ({100*sameAC/300:.1f}%)")
    print(f"  A 与 B 逐局相同数 = {sameAB}/300 ({100*sameAB/300:.1f}%)")
    print(f"  A 中位1选择次数 = {j1c}/{tdc} ({100*j1c/max(1,tdc):.1f}%)")
