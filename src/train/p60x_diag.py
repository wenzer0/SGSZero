# -*- coding: utf-8 -*-
"""P60x：为什么 A vs B ≡ B vs C 逐位相同？
假设：共态集里绝大多数是「单目标点（各臂必然同选）」，
      真正能区分 A/B/C 的「双目标点」几乎不在共态集里（一旦分歧后续状态就分叉）。
验证：把共态集按「该状态下的合法目标数」分层。"""
import os, sys, hashlib, collections, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student
from p55c_awr import awr_micro, collect_selfplay
from p60_seat import eval_seat_seq, state_align_match, SEED_SC

X, Yc, J = build_train(SEED_SC, n=1200); X,Yc,J = X[:4000],Yc[:4000],J[:4000]
net_s, jacc, *_ = train_student(X, Yc, J, SEED_SC, steps=1500)
data = collect_selfplay(SEED_SC, net_s, n_games=60)
net_a = awr_micro(net_s, data, steps=125, mode='V2')
print(f"学生 j_acc={100*jacc:.1f}%\n")

wA, rA = eval_seat_seq(SEED_SC, net_s, 'A', n=80)
wB, rB = eval_seat_seq(SEED_SC, net_s, 'B', n=80)
wC, rC = eval_seat_seq(SEED_SC, net_s, 'C', n=80)

print("=== ① 逐对比较的 (match, tot, common, total) ===")
for lab, x, y in (('A vs C', rA, rC), ('B vs C', rB, rC), ('A vs B', rA, rB)):
    m, t, c, tt = state_align_match(x, y)
    print(f"  {lab}: match={m} tot={t} common={c} union={tt}  rate={100*m/max(1,t):.1f}%")

print("\n=== ② 共态集里按「决策点类型」分层 ===")
def layer(x, y):
    m1 = {h: (seat, act) for h, seat, act in x}
    m2 = {h: (seat, act) for h, seat, act in y}
    common = set(m1) & set(m2)
    by = collections.Counter(); agree = collections.Counter()
    for h in common:
        act = m1[h][1]
        is_single_tgt = act in ('sha','juedou','guohe','shunshou')
        k = 'single-tgt-card' if is_single_tgt else 'other(equip/tao/aoe)'
        by[k] += 1
        if m1[h][0] == m2[h][0]: agree[k] += 1
    return by, agree

for lab, x, y in (('A vs C', rA, rC), ('B vs C', rB, rC), ('A vs B', rA, rB)):
    by, ag = layer(x, y)
    print(f"  [{lab}] 共态 {sum(by.values())}")
    for k in by:
        print(f"      {k}: {ag[k]}/{by[k]} = {100*ag[k]/by[k]:.1f}%")

print("\n=== ③ 关键检验：共态集里「该状态有>=2 合法目标」的点有多少 ===")
print("  （eval_seat_seq 只记录 sel，不记录 tgs 数量；用 A 臂的 row 无法判）")
print("  改用间接证据：若共态集几乎全是单目标点，则 A/B/C 在该集合上必然同选 → 100%")
print(f"  A vs C = {state_align_match(rA,rC)[0]}/{state_align_match(rA,rC)[1]}")
print(f"  B vs C = {state_align_match(rB,rC)[0]}/{state_align_match(rB,rC)[1]}")
print(f"  A vs B = {state_align_match(rA,rB)[0]}/{state_align_match(rA,rB)[1]}")
print("  → 若 B vs C 与 A vs B 逐位相同，说明区分 A/B/C 的信息未进入共态集")
