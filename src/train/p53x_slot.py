# -*- coding: utf-8 -*-
"""P53x-4：量化「训练侧 + 推理侧」双重槽位错位。
训练：label 写 12+3*ci（ci=pick 在原 cards 的索引），但 encode624 把 pick 的
      特征搬到槽0 → 只有 ci==0 的 17.6% 样本对齐。
推理：读 12+3*a（a=BC 选牌索引），特征仍在槽0 → 只有 a==0 时对齐。
"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from full_dqn import act_choices, _lt
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p53b_distill import full_mask
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

# ① 训练侧：ci 分布（已测 17.6% 对齐），补一条：槽0 的 451 段牌型 = cards[0]，非 pick
# ② 推理侧：a 分布
print("=== 推理侧：BC 牌索引 a 分布（读 12+3a 的槽）===")
S = {'tot':0}; ad = collections.Counter(); eq_ci = collections.Counter()
for sdb, nm in ((20261127,'s1'),(20281127,'s2')):
    bc = make_bc451(sdb); ad.clear(); S['tot']=0
    for gi in range(300):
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
            ad[a] += 1; S['tot'] += 1
            return og(game,p)
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
    t = S['tot']
    print(f"  [{nm}] N={t}  a 分布={sorted(ad.items())}")
    print(f"        a==0（右侧对齐）占比={100*ad.get(0,0)/max(1,t):.1f}%  "
          f"a!=0（读错槽）占比={100*(t-ad.get(0,0))/max(1,t):.1f}%")

# ② 直接验证：同一决策点，槽0 15维 vs 槽a 15维，谁真正含 pick 的目标信息
print("\n=== 直接验证：槽0 与槽 a 的目标位特征内容 ===")
bc = make_bc451(20261127)
n_cmp = 0; s0_valid = 0; sa_valid = 0; s0_has = 0
for gi in range(100):
    rng = random.Random(20261127*1000+gi)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
    og = base.use_phase_action
    def u(game, p):
        global n_cmp, s0_valid, sa_valid, s0_has
        if p.identity != 'zhu': return og(game,p)
        cards = act_choices(p)
        if not cards: return og(game,p)
        a, pick, q = full_mask(game, p, bc, cards)
        if a is None: return og(game,p)
        if pick.name not in ('sha','juedou','guohe','shunshou'): return og(game,p)
        tgs = _lt(game,p,pick)
        if len(tgs) < 2: return og(game,p)
        X = encode624(game,p,cards,pick)
        s0 = X[459:474]; sa = X[459+15*a:459+15*a+15]
        n_cmp += 1
        if abs(s0[0]-1.0) < 1e-6: s0_valid += 1
        if abs(sa[0]-1.0) < 1e-6: sa_valid += 1
        return og(game,p)
    base.use_phase_action=u; g.strat=base
    g.run_full_game(max_rounds=100)
print(f"  决策点 N={n_cmp}")
print(f"  槽0 合法标记=1（真含目标特征）: {s0_valid} ({100*s0_valid/n_cmp:.1f}%)")
print(f"  槽a 合法标记=1（推理读的槽）: {sa_valid} ({100*sa_valid/n_cmp:.1f}%)  ← 若远低于槽0 即证错位")
