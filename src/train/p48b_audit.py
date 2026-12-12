# -*- coding: utf-8 -*-
"""P48 件B：规则一致性审计（零成本）——穷举牌型×实际结算目标数。

对真实对局（三玩家全规则）记录每次 use_card 的 (牌名, len(sel))，
与规则分类（SELF_TGT=1自、AOE=全敌、单目标=1）比对，列出不一致项 + 频率。
"""
import sys, random, collections
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src', 'train'))
sys.path.insert(0, _ROOT)
from p48_legal import SELF_TGT, AOE_TGT, SINGLE_TGT
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SINGLE = ('sha', 'juedou', 'guohe', 'shunshou')
AOE = ('nanman', 'wanjian', 'taoyuan', 'wugu')
SELF = ('tao', 'wuzhong', 'shandian', 'lebu', 'bingliang', 'tiesuo',
        'huogong', 'guohe', 'wuxie', 'jiu')

def rule_max(name, ctype, n_alive):
    if ctype == 'equip':
        return 1, 'self'
    if name in SELF:
        return 1, 'self'
    if name in AOE:
        return n_alive, 'aoe'
    if name in SINGLE:
        return 1, 'single'
    return 1, 'unknown-single'

cnt = collections.Counter()
mismatch = collections.Counter()
for gi in range(120):
    seed = 20261127 * 1000 + gi
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og_use = base.use_phase_action
    og_resp = base.respond
    base2 = RuleAI(rng=random.Random(seed + 5))
    g.strat = base2
    # 包装所有玩家的 use_phase 记录出牌
    orig = base2.use_phase_action if False else None
    # 直接包装 game.use_card 太深；改用 hooks：记录每个 use_phase 后的
    # 出牌——简单方式：包装 base.use_phase_action 无法看 sel。
    # 用 recorder 或扫描历史：每回合末读 p.recordRespond/出牌记录复杂。
    # 改用最直接方案：给引擎 use_card 挂钩（不经 strat）。
    orig_use_card = g.use_card
    observed = []

    def wrapped_use(p, card, targets, as_card=None, virtual_from=None):
        n_alive = len([q for q in g.alive_players()])
        name = getattr(card, 'name', '?')
        ctype = getattr(card, 'cardtype', None)
        rmax, kind = rule_max(name, ctype, n_alive)
        cnt[(name, rmax, len(targets or []))] += 1
        if len(targets or []) != rmax:
            mismatch[(name, rmax, len(targets or []), kind)] += 1
        return orig_use_card(p, card, targets, as_card=as_card,
                             virtual_from=virtual_from)
    g.use_card = wrapped_use
    base.use_phase_action = og_use
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
print("== 不一致项（引擎实际结算目标数 ≠ 规则目标数）==")
if not mismatch:
    print("无（0 项）")
for k, v in mismatch.most_common(20):
    print(f"  {k}: {v}")
print("== 高频牌型实际目标数 ==")
for k, v in cnt.most_common(25):
    print(f"  {k}: {v}")