# -*- coding: utf-8 -*-
"""P54x-5：三训练 seed 是否真的给出不同策略？
① 各自 j 预测（中间层）② 各自评估胜率 ③ 是否只是「100% 拟合到确定性规则」"""
import os, sys, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import (build_train, train_student, eval_arm, paired_full,
                        TRAIN_SEEDS, RULE_ANCHOR)

X, Yc, J = build_train(20261127, n=3000)
print(f"训练 N={len(X)}  教师 j: 位0={100*(J==0).mean():.2f}% 位1={100*(J==1).mean():.2f}%\n")

nets = {}
for ts in TRAIN_SEEDS:
    net, jacc, jrec, jout = train_student(X, Yc, J, ts, steps=3000)
    with torch.no_grad():
        q = net(torch.from_numpy(X))
        # 抓中间层表示，看三个 net 是否真的不同
        h = net.enc(torch.from_numpy(X[:2000]))
    nets[ts] = (net, q[:,12:15].argmax(1).numpy(), h.numpy())
    print(f"ts={ts} j_acc={100*jacc:.2f}% 位1输出={100*jout:.2f}%  隐层范数均值={np.linalg.norm(h.numpy(),axis=1).mean():.3f}", flush=True)

print("\n=== 中间层表示差异（三个 net 到底学没学到不同东西）===")
k = list(nets)
for i in range(len(k)):
    for j in range(i+1, len(k)):
        h1 = nets[k[i]][2]; h2 = nets[k[j]][2]
        cos = (h1*h2).sum(1)/(np.linalg.norm(h1,axis=1)*np.linalg.norm(h2,axis=1)+1e-9)
        print(f"  ts{k[i]} vs ts{k[j]}: 隐层余弦相似度 均值={cos.mean():.6f} 最小={cos.min():.6f}")

print("\n=== 三 seed 各自评估（N=500 s1）===")
for ts in TRAIN_SEEDS:
    net = nets[ts][0]
    wA,_,_ = eval_arm(20261127, net, 'A', n=500)
    wB,_,_ = eval_arm(20261127, net, 'B', n=500)
    print(f"  ts={ts}: A={100*sum(wA)/500:.1f}% B={100*sum(wB)/500:.1f}% Δ={100*(sum(wA)-sum(wB))/500:+.1f}pt", flush=True)
