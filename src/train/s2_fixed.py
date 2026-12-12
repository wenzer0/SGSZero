# -*- coding: utf-8 -*-
"""S2 标签对齐：BC ckpt vs c 格同批逐局配对（N=300）。"""
import sys, random, math, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, N_ACTIONS
from s1_fixed import run_once

bc = DQN(36, N_ACTIONS)
bc.load_state_dict(torch.load('data_rl/bc_clone_seed1.jsonl.final.pt',
                              map_location='cpu')['state_dict'])
sb = 20261127
N = 300
diffs = []
wbc = wc = 0
cnt = {'both_w': 0, 'bc_only': 0, 'c_only': 0, 'both_l': 0}
for gi in range(N):
    seed = sb * 1000 + gi
    rb = run_once('bc', bc, seed)
    rc = run_once('c', None, seed)
    b = 1 if rb['win'] else 0
    c = 1 if rc['win'] else 0
    diffs.append(b - c)
    wbc += b; wc += c
    if b and c:
        cnt['both_w'] += 1
    elif b:
        cnt['bc_only'] += 1
    elif c:
        cnt['c_only'] += 1
    else:
        cnt['both_l'] += 1
d = sum(diffs) / N
rng = random.Random(21)
bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
b1, c1 = cnt['bc_only'], cnt['c_only']
n18 = b1 + c1
p = 0.0
for k in range(b1, n18 + 1):
    p += math.comb(n18, k) * (0.5 ** n18)
p = min(1.0, 2.0 * p)
print(f"[S2] BC vs c 同批逐局配对 N={N}:")
print(f"  BC主胜 {100*wbc/N:.1f}% c主胜 {100*wc/N:.1f}% 点差 {100*d:.1f}pt "
      f"CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}] McNemar p={p:.2e}")
print(f"  2x2: 双赢={cnt['both_w']} BC独胜={cnt['bc_only']} "
      f"c独胜={cnt['c_only']} 双输={cnt['both_l']}")
lo, hi = bs[100], bs[3900]
if hi < 0:
    verdict = 'CI上界<0: 复现后掉胜率成立'
elif lo <= 0 <= hi:
    verdict = 'CI含0: 衰减不成立，只剩「c格天花板14%本身低」'
else:
    verdict = 'BC显著高于c'
print(f"  -> {verdict}")