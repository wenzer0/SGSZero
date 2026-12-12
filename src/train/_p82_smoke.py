# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.abspath("src/train"))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from p82_mc import sample_use_pts, pair_diffs, dir_stats, ROLLS_A, ROLLS_B, ROLLS_C
pts = sample_use_pts(20261127, n_target=5)
print("采样点:", len(pts))
for tag, seeds in (('A', ROLLS_A), ('B', ROLLS_B), ('C', ROLLS_C)):
    diffs, ok, bad = pair_diffs(pts, seeds)
    st = dir_stats(diffs)
    print(f"{tag}: seeds={len(seeds)} ok={ok} bad={bad} dir={st['dir']} "
          f"std={st['std']} mean={st['mean']}")
