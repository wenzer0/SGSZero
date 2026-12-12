# -*- coding: utf-8 -*-
"""P56x-1：V2 的 A'≡A 是真空臂还是真「不退化」？
① 策略头权重前后差 ② j 预测是否变化 ③ 负 A 样本占比 ④ 梯度是否真流到 policy"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, TRAIN_SEEDS
from p55c_awr import awr_micro, collect_selfplay, eval_arm_aggr

X, Yc, J = build_train(20261127, n=1500)
net, jacc, *_ = train_student(X, Yc, J, 20261127, steps=2000)
print(f"学生 j_acc={100*jacc:.1f}%")

w_pol_before = net.policy.weight.detach().clone()
w_enc_before = net.enc[0].weight.detach().clone()

data = collect_selfplay(20261127, net, n_games=40)
print(f"自博弈样本 N={len(data)}  G 分布: 胜={sum(1 for d in data if d[2]>0.5)}/{len(data)}")

out2 = awr_micro(net, data, steps=125, mode='V2')
w_pol_after = out2.policy.weight.detach()
w_enc_after = out2.enc[0].weight.detach()
print(f"\n=== V2 权重变化 ===")
print(f"  policy.weight max|Δ| = {float((w_pol_before-w_pol_after).abs().max()):.8f}")
print(f"  enc[0].weight   max|Δ| = {float((w_enc_before-w_enc_after).abs().max()):.8f}")
print(f"  policy 权重是否完全相同 = {torch.equal(w_pol_before, w_pol_after)}")

# j 预测是否变化
with torch.no_grad():
    qb = net(torch.from_numpy(X[:2000]))[:, 12:15].argmax(1).numpy()
    qa = out2(torch.from_numpy(X[:2000]))[:, 12:15].argmax(1).numpy()
print(f"\n=== 训练集 j 预测 ===")
print(f"  学生 vs V2 一致 = {np.array_equal(qb,qa)}  不同样本数={int((qb!=qa).sum())}/2000")

# 手工算一次 V2 的反向，看 lpol 是否对 policy 有梯度
print(f"\n=== 负 A 样本占比（V 零初始时 A=G∈{{0,1}}）===")
Gs = np.array([d[2] for d in data])
print(f"  G=1 占比 {100*Gs.mean():.1f}%  G=0 占比 {100*(1-Gs.mean()):.1f}%")
print(f"  → A=G 标准化后，负 A 样本 = G 低于均值的那些（约 {100*(1-Gs.mean()):.1f}% 全部 + 部分 G=1）")
