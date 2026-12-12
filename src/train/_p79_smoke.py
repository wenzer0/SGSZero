# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.abspath("src/train"))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p79_falsif import collect_paired, awr_paired, paired_advantage
from p77_play import bc_train, collect_rule_plays
from p77_encode import encode_p77

sdb = 20261127
X, A, L, sk, dec = collect_rule_plays(sdb, n_games=8)
net, cnt = bc_train(X, A, L, sdb, steps=60, device='cuda')
Xp, Ap, Lp, AD, st = collect_paired(sdb, net, n_games=6, device='cuda')
print("配对样本:", Xp.shape, "保留", st['kept'], "丢弃", st['dropped'],
      "配对点", st['n_pair'])
print("adv 正%.1f 负%.1f 零%.1f mean%.3f std%.3f" % (
    st['adv_pos'], st['adv_neg'], st['adv_zero'], st['adv_mean'], st['adv_std']))
if len(Xp):
    awr_paired(net, Xp, Ap, Lp, AD, steps=30, device='cuda')
    print("awr ok")
