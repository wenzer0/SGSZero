# -*- coding: utf-8 -*-
"""P57x：核两处声明
① 「3 seed j_acc 全 100.0%」是否有源（日志无 j_acc）
② 「A' 已行为等价于规则 L1（A−C 1000/1000）」—— A vs C ≠ A' vs C，直接测 A' vs C
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, TRAIN_SEEDS
from p55c_awr import eval_arm_aggr, collect_selfplay, awr_micro

X, Yc, J = build_train(20261127, n=2000)
print(f"训练 N={len(X)}  教师 j 分布 位0={100*(J==0).mean():.2f}% 位1={100*(J==1).mean():.2f}%")

print("\n=== ① 三 seed 的 j_acc（日志无此字段，实测补充）===")
nets = {}
for ts in TRAIN_SEEDS:
    net, jacc, j1r, j1o = train_student(X, Yc, J, ts, steps=3000)
    nets[ts] = net
    print(f"  ts={ts}: j_acc={100*jacc:.2f}%  位1召回={100*j1r:.2f}%  位1输出={100*j1o:.2f}%", flush=True)

print("\n=== ② A' vs C 逐局一致数（V2 臂）===")
net = nets[20261127]
for sdb, nm in ((20261127,'s1'),(20281127,'s2')):
    wA, _ = eval_arm_aggr(sdb, net, 'A', n=1000)
    wC, _ = eval_arm_aggr(sdb, net, 'C', n=1000)
    data = collect_selfplay(sdb, net, n_games=60)
    net2 = awr_micro(net, data, steps=125, mode='V2')
    wAp, _ = eval_arm_aggr(sdb, net2, 'A', n=1000)
    wCp, _ = eval_arm_aggr(sdb, net2, 'C', n=1000)
    print(f"  [{nm}] A={100*sum(wA)/1000:.1f}% C={100*sum(wC)/1000:.1f}% A'={100*sum(wAp)/1000:.1f}% C'={100*sum(wCp)/1000:.1f}%")
    print(f"        A  vs C 逐局一致 = {sum(1 for a,c in zip(wA,wC) if a==c)}/1000")
    print(f"        A' vs C 逐局一致 = {sum(1 for a,c in zip(wAp,wCp) if a==c)}/1000")
    print(f"        A' vs A 逐局一致 = {sum(1 for a,c in zip(wAp,wA) if a==c)}/1000", flush=True)
