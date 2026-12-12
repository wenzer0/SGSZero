# -*- coding: utf-8 -*-
"""P54x-1：三个训练种子的 net 是否真的不同？A 与 C 是否逐局完全相同？"""
import os, sys, random, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import (build_train, train_student, eval_arm, Net624,
                        TRAIN_SEEDS, EVAL_SEEDS)

print("=== ① 三个训练 seed 的初始权重是否不同 ===")
torch.manual_seed(12345)
w_init = []
for k in range(3):
    n = Net624()
    w = n.enc[0].weight.detach().clone()
    w_init.append(w)
print(f"  强制 manual_seed(12345) 后连建 3 个网：w0==w1? {torch.equal(w_init[0],w_init[1])}")
torch.manual_seed(12345)
a = Net624(); torch.manual_seed(12345); b = Net624()
print(f"  同一 seed 重建两次 w 相同? {torch.equal(a.enc[0].weight, b.enc[0].weight)}")

print("\n=== ② 训练 3 seed，比较 net 权重与 j 预测 ===")
X, Yc, J = build_train(20261127, n=2000)
print(f"  训练样本 N={len(X)}  j 分布 0={100*(J==0).mean():.1f}% 1={100*(J==1).mean():.1f}% 2={100*(J==2).mean():.1f}%")
nets = {}
for ts in TRAIN_SEEDS:
    net, jacc, jrec, jout = train_student(X, Yc, J, ts, steps=3000)
    nets[ts] = net
    with torch.no_grad():
        pred = net(torch.from_numpy(X[:1000]))[:, 12:15].argmax(1).numpy()
    print(f"  ts={ts} j_acc={100*jacc:.1f}% 位1输出={100*jout:.1f}%", flush=True)
    nets[ts] = (net, pred)

print("\n  三 net 的 j 预测是否逐样本相同：")
p0 = nets[TRAIN_SEEDS[0]][1]
for ts in TRAIN_SEEDS[1:]:
    p = nets[ts][1]
    print(f"    ts{TRAIN_SEEDS[0]} vs ts{ts}: 一致={np.array_equal(p0,p)}  不同样本数={int((p0!=p).sum())}")

print("\n  三 net 权重是否相同：")
w0 = nets[TRAIN_SEEDS[0]][0].enc[0].weight.detach()
for ts in TRAIN_SEEDS[1:]:
    w = nets[ts][0].enc[0].weight.detach()
    print(f"    ts{TRAIN_SEEDS[0]} vs ts{ts}: max|Δw|={float((w0-w).abs().max()):.6f}")
