# -*- coding: utf-8 -*-
"""P55x-2：量化「就地修改」对 P55 读数的影响。
① 干净学生 s1/s2 基线（对照 P54 的 40.1/38.2）
② 循环顺序造成的污染：ts1 微调后 ts1 的学生已被改写，第二次评估 s2 时用的是被改写的 net
③ 深拷贝后用同样流程重跑"""
import os, sys, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, TRAIN_SEEDS, EVAL_SEEDS
from p55c_awr import eval_arm_aggr, collect_selfplay, awr_micro

X, Yc, J = build_train(20261127, n=3000)
print(f"训练 N={len(X)}  j分布 位0={100*(J==0).mean():.1f}% 位1={100*(J==1).mean():.1f}%")

print("\n=== ① 干净学生基线（未微调）===")
clean = {}
for ts in TRAIN_SEEDS:
    net, jacc, *_ = train_student(X, Yc, J, ts, steps=3000)
    clean[ts] = net
    for sdb, nm in ((20261127,'s1'),(20281127,'s2')):
        wA, st = eval_arm_aggr(sdb, net, 'A', n=1000)
        wB, _ = eval_arm_aggr(sdb, net, 'B', n=1000)
        wC, _ = eval_arm_aggr(sdb, net, 'C', n=1000)
        print(f"  ts{ts} {nm}: A={100*sum(wA)/1000:.1f}% B={100*sum(wB)/1000:.1f}% C={100*sum(wC)/1000:.1f}%", flush=True)

print("\n=== ② 复刻 P55 循环顺序（不深拷贝）===")
for ts in TRAIN_SEEDS:
    net = clean[ts]
    for sdb_e in EVAL_SEEDS:
        wA0, _ = eval_arm_aggr(sdb_e, net, 'A', n=1000)
        data = collect_selfplay(sdb_e, net, n_games=60)
        net_a = awr_micro(net, data, steps=125)
        wAp, _ = eval_arm_aggr(sdb_e, net_a, 'A', n=1000)
        nm = 's1' if sdb_e == 20261127 else 's2'
        print(f"  ts{ts} {nm}: A(学生)={100*sum(wA0)/1000:.1f}% A'(微调)={100*sum(wAp)/1000:.1f}% "
              f"(net 已被改写? {net is net_a})", flush=True)
