# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.abspath("src/train"))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p77_encode import encode_p77, DIMP77, feats_global_p77, tgt_feats_p77
from p77_play import (collect_rule_plays, bc_train, eval_playable,
                      behavior_gate)
print("DIMP77 =", DIMP77)
# 单点编码形状验证
X, A, L, sk, dec = collect_rule_plays(20261127, n_games=8)
print("采集:", X.shape, A.shape, "dim=", X.shape[1], "期望", DIMP77,
      "skip", sk, "dec", dec)
assert X.shape[1] == DIMP77, "DIM mismatch"
net, cnt = bc_train(X, A, L, 20261127, steps=120, device='cuda')
print("类分布:", cnt.astype(int).tolist())
pct, ci = eval_playable(20261127, net, n=10, device='cuda')
print(f"smoke 胜率={pct:.1f}±{ci:.1f}%")
gate = behavior_gate(20261127, net, n=10, device='cuda')
print(f"smoke 行为门 all={gate['all_rate']:.1f}% play={gate['play_rate']:.1f}% "
      f"pts={gate['n_pts']}/{gate['n_play']}")
