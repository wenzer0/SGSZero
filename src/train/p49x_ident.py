# -*- coding: utf-8 -*-
"""P49x-ident：451 维表示的可辨识性上界。
同一 451 向量 → 不同局面（hp/回合/敌方手牌）时，任何函数都无法区分。
报：组内标签一致性 + 贝叶斯最优准确率上界（= 各组多数类占比之和）。"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p49_target import pick_one, enemies
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

key2lab = collections.defaultdict(lambda: {'full': [], 'l1': [], 'l4': [], 'n': 0})
D = 0
for gi in range(400):
    sd = 20261127*1000 + gi
    rng = random.Random(sd)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder = None
    og = base.use_phase_action
    def u_phase(game, p):
        global D
        if p.identity != 'zhu': return og(game, p)
        if not (getattr(p, 'hand', []) or []): return og(game, p)
        cards = act_choices(p)
        if not cards: return og(game, p)
        s = seq_encode(game, p, 1)[0]
        key = s.tobytes()
        rec = key2lab[key]
        rec['n'] += 1; D += 1
        rec['full'].append(int(p.hp >= p.maxHp))
        # 只对有 >=2 合法敌人目标的单目标牌记录「打谁」
        en = enemies(game, p)
        cands = [c for c in cards if len([q for q in _lt(game, p, c) if q in en]) >= 2]
        if cands:
            c = cands[0]
            tgs = _lt(game, p, c)
            t1 = pick_one(game, p, 'L1', tgs)
            t4 = pick_one(game, p, 'L4', tgs)
            if t1 is not None: rec['l1'].append(t1.seat)
            if t4 is not None: rec['l4'].append(t4.seat)
        return False
    base.use_phase_action = u_phase; g.strat = base
    g.run_full_game(max_rounds=100)

K = len(key2lab)
sizes = [r['n'] for r in key2lab.values()]
print(f"zhu 决策 D={D}  唯一 451 向量 K={K}  平均组大小={D/K:.2f}  最大组={max(sizes)}")
print(f"仅出现 1 次的输入占比 = {100*sum(1 for s in sizes if s==1)/K:.1f}%")
print()
def upper(labkey, name, base_rate):
    tot = 0; N = 0; incons = 0; groups = 0
    for r in key2lab.values():
        v = r[labkey]
        if not v: continue
        groups += 1; N += len(v)
        c = collections.Counter(v)
        tot += max(c.values())
        if len(c) > 1: incons += len(v)
    acc = 100.0*tot/N if N else 0
    print(f"[{name}] 样本 N={N} 组数={groups}  "
          f"组内不一致样本占比={100*incons/N:.1f}%  "
          f"贝叶斯最优准确率上界={acc:.1f}%  (多数类基线 {100*base_rate:.1f}%)")
    return acc

fr = sum(1 for r in key2lab.values() for x in r['full'] if x)/D
upper('full', 'T1 是否满血', fr)
# 目标：2 选 1，多数类基线取 50%
upper('l1', 'T2 L1目标(2选1)', 0.5)
upper('l4', 'T3 L4目标(2选1)', 0.5)
print()
print("说明：贝叶斯最优准确率 = 每个输入组取多数类的准确率之和；")
print("它是「任何以 451 向量为唯一输入的函数」的准确率上限。")
