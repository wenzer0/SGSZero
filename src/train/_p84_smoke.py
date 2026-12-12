# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.abspath("src/train"))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from p84_match import V1, V2, run_series
# 小验证：V1 vs V2 各 40 局（n=20, rep 0/1）链通
w1 = run_series(V1, 20261127, 20, 0)
w2 = run_series(V2, 20261127, 20, 0)
print(f"V1={w1}/20 V2={w2}/20 差={100.0*(w1-w2)/20:+.1f}pt")
w1 = run_series(V1, 20261127, 20, 1)
w2 = run_series(V2, 20261127, 20, 1)
print(f"rep1 V1={w1}/20 V2={w2}/20 差={100.0*(w1-w2)/20:+.1f}pt")
