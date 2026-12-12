# -*- coding: utf-8 -*-
"""P55x-1：NetAWR 是否就地修改学生 net？"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, TRAIN_SEEDS
from p55c_awr import NetAWR, awr_micro, collect_selfplay

X, Yc, J = build_train(20261127, n=1500)
net, jacc, jrec, jout = train_student(X, Yc, J, 20261127, steps=2000)
print(f"学生 j_acc={100*jacc:.1f}%")

# ① 引用检查
nw = NetAWR(net)
print(f"\n=== ① 引用检查 ===")
print(f"  nw.enc is net.enc        : {nw.enc is net.enc}")
print(f"  nw.policy is net.policy  : {nw.policy is net.policy}")
out = awr_micro(net, collect_selfplay(20261127, net, n_games=20), steps=40)
print(f"  out.enc is net.enc       : {out.enc is net.enc}")
print(f"  out.policy is net.policy : {out.policy is net.policy}")

# ② 微调前后 net 权重是否变化
X2, Yc2, J2 = build_train(20261127, n=1500)
net2, *_ = train_student(X2, Yc2, J2, 20261127, steps=2000)
w_before = net2.enc[0].weight.detach().clone()
data = collect_selfplay(20261127, net2, n_games=20)
print(f"\n=== ② 微调前后权重 ===")
print(f"  自博弈样本数 = {len(data)}")
net_ft = awr_micro(net2, data, steps=40)
w_after = net2.enc[0].weight.detach()
print(f"  net2（原学生）enc[0].weight max|Δ| = {float((w_before-w_after).abs().max()):.6f}")
print(f"  net_ft.enc is net2.enc = {net_ft.enc is net2.enc}")
print(f"  → 若 max|Δ|>0 且 is=True：学生 net 被就地改写")
