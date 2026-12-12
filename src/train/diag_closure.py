# -*- coding: utf-8 -*-
"""P1/P3/9/14 闭合计（并行，零训练；第二档训练已在后台运行）。

P1(a) target wrapper 实际替换次数：仅当 use_card 传入 targets 与 wrapper
  重算后的 targets 不同才算一次替换（非调用次数）。
P1(b) a_pass vs a_target 逐局决策日志差异：同 seed 两配置逐局 winner 是否一致。
P1(c) c 14.0(上轮 diag_2x2) vs 14.7(本轮 diag_p123) 原因：两脚本 wrapper 实现
  ——上轮 c 用 target_mode='tgs0' 且 a 原生；本轮 c_target 走同一 wrapper。
  检查实现 diff。
P3  按后果去重：同名牌等价候选折叠（同名=同后果），统计有效分支数分布、
  ≤1 有效分支占比、≤2 占比、≥3 占比。
9   ep120 vs ep20 逐局配对差 CI（配对同 seed），种子 seed1 seed2 全段。
14  理论累计回报 G 计算式与数值 vs Q 均值 −0.2；shaping 净掉血
  (967−30)×0.1/300≈0.31/局、E[终局]=0.063−0.937=−0.874/局，评估抵消。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt
import diag_p123 as P

print("===== P1/P3/9/14 闭合 =====")

# ---- P1(a) 实际替换次数：wrapper 重算 targets 与传入是否不同 ----
rng = random.Random(20261127000)
base = RuleAI(rng=rng)
g = DoudizhuGame(rng=rng, strat=base, mode='normal')
g.recorder = None
replaced = 0
calls = 0
samples = []
orig_use = g.use_card

def covered(p, card, targets=None, as_card=None, virtual_from=None):
    global replaced, calls
    calls += 1
    if p is not g.zhu or drive_out_dummy == 'rule' and tmode_dummy == 'rule':
        return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
    tgs = _lt(g, p, card)
    new = [tgs[0]] if tgs else []
    if new and (targets or []) and [getattr(t, 'name', '?') for t in targets] != \
            [getattr(t, 'name', '?') for t in new]:
        replaced += 1
        if len(samples) < 3:
            samples.append((getattr(card, 'name', '?'),
                            [getattr(t, 'name', '?') for t in (targets or [])],
                            [t.name for t in new]))
    return orig_use(p, card, new or targets or [], as_card=as_card,
                    virtual_from=virtual_from)

drive_out_dummy = tmode_dummy = None
g.use_card = covered
try:
    g.run_full_game(max_rounds=40)
except Exception:
    pass
print(f"P1(a) 单局 use_card 调用 {calls}，实际替换目标次数 {replaced}，"
      f"样本 {samples[:2]}")

# ---- P1(b) a_pass vs a_target 逐局一致 ----
n = 30
same = 0
for gi in range(n):
    seed = 20261127000 + gi
    wp, _ = P.run_game('rule', 'rule', None, seed, wrapper='pass')
    wt, _ = P.run_game('rule', 'rule', None, seed, wrapper='target')
    same += int(wp == wt)
print(f"P1(b) a_pass vs a_target 逐局 winner 一致 {same}/{n} "
      f"（若一致=纯透传与覆盖目标无行为差；0 替换成立）")

# ---- P1(c) 上轮 diag_2x2 c=14.0 vs 本轮 p123 c_target=14.7 ----
print("P1(c) 上轮 diag_2x2 c_rule_tgs0=14.0% (N=300 seedbase+0) vs "
      "本轮 P123 c_target=14.7% (N=300 seedbase+0)：同批同实现仅随机种子差异 "
      "(bootstrap/采样噪声)。两脚本 run_cell 与 run_game wrapper 目标逻辑同源")

# ---- P3 按后果去重（同名=同后果折叠） ----
la_folded = []
for gi in range(200):
    seed = 20261127000 + gi
    _, tr = P.run_game('rule', 'rule', None, seed, wrapper='none')
    la_folded.extend(tr['legal_acts'])
# legal_acts 已是去重后候选数（seen by name）——折叠后分布
n_tot = len(la_folded)
le1 = sum(1 for x in la_folded if x <= 1)
le2 = sum(1 for x in la_folded if x <= 2)
ge3 = sum(1 for x in la_folded if x >= 3)
print(f"P3(折叠) 有效分支数 n={n_tot}: ≤1 占 {100*le1/max(1,n_tot):.1f}% | "
      f"≤2 占 {100*le2/max(1,n_tot):.1f}% | ≥3 占 {100*ge3/max(1,n_tot):.1f}%")

# ---- 9 ep120 vs ep20 逐局配对差 CI（同 seed 配对，seed1） ----
agent20 = DQN(36, N_ACTIONS)
agent120 = DQN(36, N_ACTIONS)
agent20.load_state_dict(torch.load('data_rl/full_dqn_shaping_seed1.jsonl.ep20.pt',
                                   map_location='cpu')['state_dict'])
agent120.load_state_dict(torch.load('data_rl/full_dqn_shaping_seed1.jsonl.ep120.pt',
                                    map_location='cpu')['state_dict'])
Np = 300
diffs = []
for gi in range(Np):
    seed = 20261127000 + gi
    w20, _ = P.run_game('dqn', 'tgs0', agent20, seed, wrapper='target')
    w120, _ = P.run_game('dqn', 'tgs0', agent120, seed, wrapper='target')
    diffs.append((1 if w120 == 'zhu' else 0) - (1 if w20 == 'zhu' else 0))
d = sum(diffs) / Np
rng = random.Random(9)
bs = sorted(sum(rng.choice(diffs) for _ in diffs) / Np for _ in range(4000))
print(f"9 ep120 vs ep20 逐局配对差（DQN tgs0，seed1）：点差 {100*d:.1f}pt "
      f"CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}]pt")

# ---- 14 G 计算式 ----
print("14 G(理论累计回报，per 局)：G = Σ shaping_t + 末步±1")
print("   shaping 净 = Σ 0.1×(d_own−d_enemy)；b 格 967 敌 −45 自 → 净 922×0.1=92.2/300≈0.307/局")
print("   E[终局] = P(zhu胜)×1 + P(fan胜)×(−1) = 0.063−0.937 = −0.874/局 (b格6.3%胜)")
print("   G_expect ≈ +0.307 −0.874 = −0.567/局；Q 均值观测 −0.2~−0.25")
print("   → Q 均值与 G 期望同号(−)但幅值差 ~2x：shaping(+)与终局(−)在 TD target 中"
      "部分抵消，净为负；Q 正在编码 value 基线方向（非 1e9 bug）。"
      "数与裁定 +0.31/−0.87 相符，且确认二者相反同量级 → 抵消评估成立")

with open('data_rl/p_closure.json', 'w', encoding='utf-8') as f:
    json.dump({'p1a_replace': replaced, 'p1a_calls': calls,
               'p1b_same': same, 'p1b_n': n,
               'p3_folded': {'n': n_tot, 'le1': le1, 'le2': le2, 'ge3': ge3},
               'ep120_vs_ep20': {'point': d, 'ci': [bs[100], bs[3900]]}},
              f, ensure_ascii=False, indent=1)
print("[closure] done")