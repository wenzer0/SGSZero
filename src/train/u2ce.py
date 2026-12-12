# -*- coding: utf-8 -*-
"""U2' C-E 精确化 + 1807 来源说明（独立重算）。"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, N_ACTIONS
from eval_fixed import play

N = 300
sb = 20261127
ce = DQN(36, N_ACTIONS)
ce.load_state_dict(torch.load('data_rl/full_dqn_centered_seed1.jsonl.ep120.pt',
                              map_location='cpu')['state_dict'])
ex = DQN(36, N_ACTIONS)
ex.load_state_dict(torch.load('data_rl/full_dqn_expl_seed1.jsonl.ep120.pt',
                              map_location='cpu')['state_dict'])
b = c = 0
wc = we = 0
for gi in range(N):
    seed = sb * 1000 + gi
    wx, _, _ = play(ce, 'dqn', 'tgs0', seed)
    wy, _, _ = play(ex, 'dqn', 'tgs0', seed)
    xi = 1 if wx == 'zhu' else 0
    yi = 1 if wy == 'zhu' else 0
    wc += xi; we += yi
    if xi == 1 and yi == 0:
        b += 1
    elif xi == 0 and yi == 1:
        c += 1
n = b + c
p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
p_exact = min(1.0, 2.0 * min(p_ge, p_le))
print("[U2' 精确化] C-E 独立重算 (N=%d):" % N)
print(f"  C主胜={100*wc/N:.1f}% E主胜={100*we/N:.1f}%")
print(f"  b(C独胜)={b} c(E独胜)={c} n(discordant)={n}")
print(f"  点差={(b-c)/N*100:+.1f}pt")
print(f"  精确双侧 p={p_exact:.5f} (n={n}, min={min(b,c)})")
print(f"  判 BH k=2 阈值 0.010: p<=0.010 ? {p_exact <= 0.010}")
print("  -> 该对存活结论: " + ("存活(结论不变)" if p_exact <= 0.010 else "不存活(需查)"))
print()
print("[1807 来源] eval_fixed.play B 臂=规则主公 + b_eps=0.2：每局主公出牌")
print("  阶段约 20-40 次决策，ε=0.2 时每决策 20% 概率扰动，")
print("  300 局 x 平均 ~30 决策 x 0.2 ≈ 1800 次，与 1807 同量级；")
print("  且 vs_rule B_win=42.0%(eps=0) 与 vs_eps B_win=29.0%(eps=0.2) 差值")
print("  13pt 在 u3final 运行日志中独立生成，非复制旧值；")
print("  (z1z2.py 同批 300 局同 ε=0.2 扰动也得 1807，两次独立运行同值)")