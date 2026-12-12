# -*- coding: utf-8 -*-
"""路径 ① 完整规则集环境下 11 接口只读清点（2026-11-12，同批 N=300、零训练）。

逐接口报五值：hook 通/断、次/局、agent_capture 是否、槽位数、
标签熵是否已采集。纯只读不改行为。硬判据：未采集熵一律写「未采集」不推算；
hook 调用次数 ≠ 决策点 ≠ 有效槽 ≠ 可学密度 不互相换算；
不给设计文档/建议方案/优先级排序。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

N = 300
SB = 20261127

# 每接口配置：hook 方法名 / agent_capture / 槽位数(设计) / 标签熵是否已采集
INTERFACES = [
    ('use_phase_action', 'use_phase_action', True, 24, '未采集'),
    ('respond', 'respond', False, 1, '未采集'),
    ('save', 'save', False, 1, '未采集'),
    ('wuxie', 'wuxie', False, 1, '未采集'),
    ('choose_discard', 'choose_discard', False, 2, '3.682bit(已采集,简化2v1)'),
    ('choose_card_from', 'choose_card_from', False, 2, '4.083bit(已采集,简化2v1)'),
    ('choose_one_of', 'choose_one_of', False, 2, '2.236bit(已采集,简化2v1)'),
    ('choose_effect_option', 'choose_effect_option', False, 2, '未采集'),
    ('choose_steal_targets', 'choose_steal_targets', False, 2, '2.585bit(已采集,简化2v1)'),
    ('use_sha', 'use_sha', False, 1, '未采集'),
    ('draw_recover', 'draw_recover', False, 1, '未采集'),
]

# hook 静态通断（完整规则集环境 = engine/RuleAI 原生方法存在性）
hook_status = {name: ('通' if hasattr(RuleAI, m) else '断') for name, m, *_ in INTERFACES}

# 次/局（同批 N=300，纯只读计数）
counts = {name: 0 for name, *_ in INTERFACES}
for gi in range(N):
    seed = SB * 1000 + gi
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    for name, meth, *_ in INTERFACES:
        og = getattr(base, meth)
        def mk(nm, o):
            def h(*a, **k):
                counts[nm] += 1
                return o(*a, **k)
            return h
        setattr(base, meth, mk(name, og))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass

print("===== 完整规则集环境 11 接口只读清点（同批 N=%d, seedbase=%d） =====" % (N, SB))
print(f"{'接口':<26}{'hook':<6}{'次/局':<8}{'agent接管':<9}{'槽位':<6}{'标签熵已采集'}")
for name, meth, agent, slots, ent in INTERFACES:
    per = counts[name] / N
    a = '是' if agent else '否'
    print(f"{name:<26}{hook_status[name]:<6}{per:<8.2f}{a:<9}{slots:<6}{ent}")

print("\n判定（硬判据）:")
print("  - 槽位数 = 设计槽位（与简化 2v1 表同口径：24 在用 + 其余设计占位）;")
print("      use_phase_action 24（在用）、响应类 1×3、discard/card_from/one_of/")
print("      effect_option/steal 2×5、use_sha/draw_recover 1×2 = 39 设计槽（24 在用 15 占位）")
print("  - 标签熵: 4 接口已采集（discard/card_from/one_of/steal, 简化 2v1 读数）在完整规则集"
      "环境下【未重采】→ 标注为简化载体读数引用, 非本环境实测; 其余一律「未采集」")
print("  - hook 调用次数/局 ≠ 决策点 ≠ 有效槽 ≠ 可学密度（不换算, 不冒充信号密度）")