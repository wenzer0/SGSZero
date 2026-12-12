# -*- coding: utf-8 -*-
"""P53x：①学生目标头在评估点的 j 分布 ②训练 ci 分布 vs 评估 a 分布
③12+3a 三 logits 是否全 ≈0（未受监督）④教师标签 y_teacher[2] 是否误标自指"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p53b_distill import build_train, train_student, Net624, full_mask
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

print("=== ① 训练集标签统计 ===")
X, Y_t, Y_c = build_train(20261127, n=600)
print(f"训练样本 N={len(X)}  d={X.shape[1]}")
# 训练时 ci（prior 牌索引）与目标位非零位置
ci_dist = collections.Counter()
tgt_nonzero_pos = collections.Counter()
y2_bad = 0
for yv in Y_t:
    nz = np.nonzero(yv[12:45] > 0.5)[0]
    if len(nz) == 1:
        pos = int(nz[0]); slot = pos // 3; j = pos % 3
        ci_dist[slot] += 1
        if j == 2: y2_bad += 1
print(f"教师目标位非零所在【牌槽】分布 (前10): {ci_dist.most_common(10)}")
print(f"  覆盖的不同牌槽数 = {len(ci_dist)}/12")
print(f"  j=2（自指位）被当作目标的次数 = {y2_bad} ({100*y2_bad/len(X):.2f}%)  ← 若 >0 是标签错")

print()
print("=== ② 受监督的目标位三元组只有 12 组中的几个 ===")
covered = sorted(ci_dist)
print(f"  受监督的 12+3k 三元组: k ∈ {covered}")
print(f"  从未受监督（target 恒 0）: k ∉ {covered} 共 {12-len(covered)} 组 × 3 = {(12-len(covered))*3} 维")
print("  → 其余 33-(3*len(covered)) 维 logits 被 MSE 拉向 0")

print()
print("=== ③ 评估时 BC 选牌索引 a 的分布（是否落在受监督槽内）===")
for sdb, nm in ((20261127,'s1'),):
    bc = make_bc451(sdb)
    a_dist = collections.Counter(); j_dist = collections.Counter()
    S = {'tot':0}
    q_pad = []
    for gi in range(250):
        rng = random.Random(sdb*1000+gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            a, pick, q = full_mask(game, p, bc, cards)
            if a is None: return og(game,p)
            if pick.name not in ('sha','juedou','guohe','shunshou'): return og(game,p)
            tgs = _lt(game,p,pick)
            if len(tgs) < 2: return og(game,p)
            a_dist[a] += 1; S['tot'] += 1
            return og(game,p)
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
    tot = S['tot']
    print(f"  [{nm}] N={tot}  BC 牌索引 a 分布: {sorted(a_dist.items())}")
    print(f"  → 受监督槽 {covered} 之外的决策占比 = "
          f"{100*sum(v for k,v in a_dist.items() if k not in covered)/max(1,tot):.1f}%")
