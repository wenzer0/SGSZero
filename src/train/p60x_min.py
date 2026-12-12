# -*- coding: utf-8 -*-
"""P60x：逐局对齐（与主脚本同构），找出 B vs C ≡ A vs B 的根因。"""
import os, sys, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from p54b_repro import build_train, train_student
from p60_seat import eval_seat_seq, state_align_match, SEED_SC

X,Yc,J = build_train(SEED_SC, n=1200); X,Yc,J = X[:4000],Yc[:4000],J[:4000]
net, jacc, *_ = train_student(X,Yc,J,SEED_SC,steps=1500)
print(f"j_acc={100*jacc:.1f}%\n")

def run(arm): return eval_seat_seq(SEED_SC, net, arm, n=80)
wA, rA = run('A'); wB, rB = run('B'); wC, rC = run('C')

def agg(lab, x, y, per_game_detail=False):
    M=T=C=TT=0
    pergame=[]
    for g1, g2 in zip(x, y):
        m,t,c,tt = state_align_match(g1,g2)
        M+=m; T+=t; C+=c; TT+=tt
        pergame.append((m,t,c,tt))
    print(f"{lab}: match={M} tot={T} common={C} union={TT} rate={100*M/max(1,T):.1f}%")
    return (M,T,C,TT), pergame

print("=== 逐局聚合（与主脚本同构）===")
iAC,_ = agg('A vs C', rA, rC)
iBC,_ = agg('B vs C', rB, rC)
iAB,_ = agg('A vs B', rA, rB)
print(f"\nB vs C == A vs B ? {iBC == iAB}  {iBC} vs {iAB}")

print("\n=== 逐局对比：B vs C 与 A vs B 是否每局都相同 ===")
_, pgBC = agg.__wrapped__ if False else (None, None)
MBC=[]; MAB=[]
for g1,g2 in zip(rB,rC): MBC.append(state_align_match(g1,g2))
for g1,g2 in zip(rA,rB): MAB.append(state_align_match(g1,g2))
same = sum(1 for a,b in zip(MBC,MAB) if a==b)
print(f"  80 局中 (m,t,c,tt) 完全相同的局数 = {same}/80")

print("\n=== 分叉情况：每局共态点数 ===")
for lab, x, y in (('A vs C',rA,rC),('B vs C',rB,rC),('A vs B',rA,rB)):
    cc = [state_align_match(g1,g2)[2] for g1,g2 in zip(x,y)]
    ll = [len(g) for g in x]
    print(f"  {lab}: 共态点 均值={np.mean(cc):.1f} 中位={np.median(cc):.0f} | A臂决策点 均值={np.mean(ll):.1f}")
