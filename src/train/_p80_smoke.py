# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.abspath("src/train"))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from p80_dir import enumerate_windows, dir_consistency, replay_to_window

sdb = 20261127
for iface in ('respond', 'save', 'wuxie'):
    cands = enumerate_windows(sdb, iface, n_games=10)
    print(f"[{iface}] 10局候选窗口={len(cands)} 前5={cands[:5]}")
# 单窗口重放验证
cands = enumerate_windows(sdb, 'respond', n_games=10)
if cands:
    gi, k = cands[0]
    wa = replay_to_window(sdb*1000+gi, 'respond', k, 'A', 101)
    wb = replay_to_window(sdb*1000+gi, 'respond', k, 'B', 101)
    print(f"单点 respond gi={gi} k={k}: rA={wa} rB={wb} d={None if wa is None or wb is None else round(wa-wb,3)}")
r = dir_consistency(sdb, 'respond', n_target=3)
print("respond 3点方向:", r)
