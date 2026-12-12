# -*- coding: utf-8 -*-
"""U2'：Z2 十对精确 McNemar p 与 CI 对齐重算（零训练）。
逐一重算每对 discordant 计数（b=A独胜 c=B独胜）、精确二项双侧 p、
BH-FDR 完整排序表，与 Z2 的 CI 对齐。检验方法与 z2_matrix 同源（同批
逐局配对），但逐对单独算 p 并给全排序。
"""
import itertools, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, N_ACTIONS
from eval_fixed import play

N = 300
sb = 20261127
CK = {
    'S': 'data_rl/full_dqn_shaping_seed1.jsonl.ep120.pt',
    'C': 'data_rl/full_dqn_centered_seed1.jsonl.ep120.pt',
    'B': 'data_rl/full_dqn_bc_seed1.jsonl.ep120.pt',
    'E': 'data_rl/full_dqn_expl_seed1.jsonl.ep120.pt',
    'D': 'data_rl/full_dqn_decouple_seed1.jsonl.ep120.pt',
}
nets = {}
for k, p in CK.items():
    a = DQN(36, N_ACTIONS)
    a.load_state_dict(torch.load(p, map_location='cpu')['state_dict'])
    nets[k] = a


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0, 0
    p_ge = 0.0
    for k in range(b, n + 1):
        p_ge += math.comb(n, k) * 0.5 ** n
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2.0 * min(p_ge, p_le)), n


rows = []
for x, y in itertools.combinations('SCBED', 2):
    b = c = 0
    for gi in range(N):
        seed = sb * 1000 + gi
        wx, _ = play(nets[x], 'dqn', 'tgs0', seed)
        wy, _ = play(nets[y], 'dqn', 'tgs0', seed)
        xi = 1 if wx == 'zhu' else 0
        yi = 1 if wy == 'zhu' else 0
        if xi == 1 and yi == 0:
            b += 1
        elif xi == 0 and yi == 1:
            c += 1
    p, disc = mcnemar_exact(b, c)
    rows.append({'pair': f'{x}-{y}', 'b': b, 'c': c, 'discordant': disc, 'p': p})

print("[U2'] Z2 十对精确 McNemar（同批 N=300）:")
for r in rows:
    ci_note = {'S-C': '[0.3,6.3] 不含0', 'S-D': '[0.7,6.7] 不含0',
               'C-B': '[-7.3,-1.3] 不含0', 'C-E': '[-8.7,-2.0] 不含0',
               'B-D': '[1.7,8.0] 不含0', 'E-D': '[2.3,9.0] 不含0'}.get(r['pair'], '')
    print(f"  {r['pair']}: b={r['b']} c={r['c']} discordant={r['discordant']} "
          f"p={r['p']:.4f}  CI{ci_note}")
# BH-FDR 完整排序
ps = sorted((r['p'], r['pair']) for r in rows)
m = len(ps)
print(f"\n[U2'] BH-FDR(0.05) m={m} 排序表:")
survive = []
for i, (pv, pair) in enumerate(ps):
    thr = 0.05 * (i + 1) / m
    ok = pv <= thr
    if ok:
        survive.append(pair)
    print(f"  k={i+1}: {pair} p_(k)={pv:.4f} 阈值={thr:.4f} "
          f"{'通过' if ok else '未过'}")
print(f"  校正后存活: {survive}（{len(survive)} 对）")
for p3 in ('S-D', 'B-D', 'E-D'):
    print(f"  R3相关 {p3}: {'存活' if p3 in survive else '未存活'}")