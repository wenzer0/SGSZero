# -*- coding: utf-8 -*-
"""P54x-3：独立复现 P54 件B 三臂（训练 seed 20261127，N=1000 双评估 seed）。
同时记录 A 与 C 的逐局一致性、Az 与 B 的逐局一致性。"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, eval_arm, paired_full, TRAIN_SEEDS, RULE_ANCHOR

X, Yc, J = build_train(20261127, n=6000)
print(f"训练 N={len(X)}  教师 j 分布: 位0={100*(J==0).mean():.2f}% 位1={100*(J==1).mean():.2f}% 位2={100*(J==2).mean():.2f}%", flush=True)
net, jacc, jrec, jout = train_student(X, Yc, J, 20261127, steps=3000)
print(f"训练指标: j_acc={100*jacc:.2f}% 位1召回={100*jrec:.2f}% 位1输出={100*jout:.2f}%（教师 {100*(J==1).mean():.2f}%，同口径）", flush=True)

for sdb, nm in ((20261127,'s1'), (20281127,'s2')):
    wA, j1c, tdc = eval_arm(sdb, net, 'A')
    wB, _, _ = eval_arm(sdb, net, 'B')
    wC, _, _ = eval_arm(sdb, net, 'C')
    wAz, _, _ = eval_arm(sdb, net, 'A', zero_tgt=True)
    pAB = paired_full(wA, wB, seed=9900+sdb%1000)
    pAC = paired_full(wA, wC, seed=9001+sdb%1000)
    pAAz = paired_full(wA, wAz, seed=9002+sdb%1000)
    pBAz = paired_full(wB, wAz, seed=9911+sdb%1000)
    sameAC = sum(1 for a,c in zip(wA,wC) if a==c)
    sameBAz = sum(1 for b,z in zip(wB,wAz) if b==z)
    print(f"\n[{nm}] A={100*sum(wA)/1000:.1f}% B={100*sum(wB)/1000:.1f}% C={100*sum(wC)/1000:.1f}% Az={100*sum(wAz)/1000:.1f}%", flush=True)
    print(f"  A−B={pAB[0]:+.2f} CI[{pAB[1][0]:+.2f},{pAB[1][1]:+.2f}] 2×2{pAB[2]} p={pAB[3]:.2e}", flush=True)
    print(f"  A−C={pAC[0]:+.2f} CI[{pAC[1][0]:+.2f},{pAC[1][1]:+.2f}] 2×2{pAC[2]} p={pAC[3]:.2e}", flush=True)
    print(f"  A−Az={pAAz[0]:+.2f} CI[{pAAz[1][0]:+.2f},{pAAz[1][1]:+.2f}] 2×2{pAAz[2]}", flush=True)
    print(f"  B−Az={pBAz[0]:+.2f} CI[{pBAz[1][0]:+.2f},{pBAz[1][1]:+.2f}] 2×2{pBAz[2]}", flush=True)
    print(f"  A 与 C 逐局相同={sameAC}/1000   B 与 Az 逐局相同={sameBAz}/1000", flush=True)
    print(f"  评估位1输出率={100*j1c/max(1,tdc):.1f}% (决策点 {tdc})", flush=True)
