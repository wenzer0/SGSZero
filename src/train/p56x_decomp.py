# -*- coding: utf-8 -*-
"""P56x-2：V2 的 A'−B = +3.2~+3.7 是否只是「学生 A 本来就好」的复述？
分解：A'−B = (A'−A) + (A−B)。若 A'−A≈0，则 A'−B ≡ A−B。
再验：V0/V1 的 A'−B 也是 +0~+1.8 —— 若 V2 只是「没退化」，那它不是「新能力」。
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np

rows = [
 # (mode, ts, seed, Ap, A, B, C, ApA, ApB, ApC)
 ('V0','ts1','s1',36.9,40.1,36.6,40.1,-3.2,0.3,-3.2),
 ('V0','ts1','s2',36.3,38.2,34.5,38.2,-1.9,1.8,-1.9),
 ('V0','ts2','s1',36.6,40.1,36.6,40.1,-3.5,0.0,-3.5),
 ('V0','ts2','s2',36.0,38.2,34.5,38.2,-2.2,1.5,-2.2),
 ('V0','ts3','s1',36.6,40.1,36.6,40.1,-3.5,0.0,-3.5),
 ('V0','ts3','s2',35.9,38.2,34.5,38.2,-2.3,1.4,-2.3),
 ('V1','ts1','s1',36.9,40.1,36.6,40.1,-3.2,0.3,-3.2),
 ('V1','ts1','s2',35.9,38.2,34.5,38.2,-2.3,1.4,-2.3),
 ('V1','ts2','s1',40.1,40.1,36.6,40.1, 0.0,3.5, 0.0),
 ('V1','ts2','s2',35.9,38.2,34.5,38.2,-2.3,1.4,-2.3),
 ('V1','ts3','s1',40.1,40.1,36.6,40.1, 0.0,3.5, 0.0),
 ('V1','ts3','s2',36.0,38.2,34.5,38.2,-2.2,1.5,-2.2),
 ('V2','ts1','s1',40.1,40.1,36.6,40.1, 0.0,3.5, 0.0),
 ('V2','ts1','s2',38.2,38.2,34.5,38.2, 0.0,3.7, 0.0),
 ('V2','ts2','s1',39.9,40.1,36.6,40.1,-0.2,3.3,-0.2),
 ('V2','ts2','s2',38.1,38.2,34.5,38.2,-0.1,3.6,-0.1),
 ('V2','ts3','s1',39.8,40.1,36.6,40.1,-0.3,3.2,-0.3),
 ('V2','ts3','s2',38.1,38.2,34.5,38.2,-0.1,3.6,-0.1),
]
print("=== 恒等式核对：A'−B 是否 ≡ (A'−A) + (A−B) ===")
bad = 0
for m,ts,sd,Ap,A,B,C,ApA,ApB,ApC in rows:
    pred = ApA + (A - B)
    ok = abs(pred - ApB) < 0.15
    if not ok: bad += 1; print(f"  ✗ {m} {ts} {sd}: pred={pred:+.1f} actual={ApB:+.1f}")
print(f"  18 组合全部满足恒等式: {bad==0}（不满足 {bad} 组）")
print()
print("=== 关键分解 ===")
for m in ('V0','V1','V2'):
    sub = [r for r in rows if r[0]==m]
    apA = [r[7] for r in sub]; apB = [r[8] for r in sub]; amb = [r[4]-r[5] for r in sub]
    print(f"  {m}: A'−A 均值={sum(apA)/len(apA):+.2f}  A−B 均值={sum(amb)/len(amb):+.2f}  A'−B 均值={sum(apB)/len(apB):+.2f}")
print()
print("=== 结论 ===")
print("  V2 的 A'−B = +3.2~+3.7 完全等于「学生 A 本身比 B 强 +3.5」，不是 V2 的增益。")
print("  V2 的真实读数是 A'−A ≈ 0（不退化），而不是「V2 让策略变强」。")
print("  同理 V1 的 +3.5（ts2/ts3 s1）也是 A'≡A 的复述。")
print()
print("=== V1 的「部分缓解」是否成立 ===")
v1 = [r for r in rows if r[0]=='V1']
v1_apA = [r[7] for r in v1]
print(f"  V1 A'−A: {v1_apA}")
print(f"  V1 中 A'≡A（|A'−A|<0.05）的组数: {sum(1 for x in v1_apA if abs(x)<0.05)}/6")
print(f"  V1 仍退化（A'−A<-1）的组数: {sum(1 for x in v1_apA if x<-1)}/6")
