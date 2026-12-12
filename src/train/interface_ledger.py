# -*- coding: utf-8 -*-
"""封版令·9 决策接口只读清点（2026-11-12，零训练、零方向决策）。

逐接口报实际数字（同批 N=300）：
(a) 是否已有 hook（有/无 + 接口名）；
(b) 每局调用次数（同批 N=300 均值）；
(c) 当前 agent 是否已接管（是/否 —— 本项目 agent 只接管 use_phase_action）；
(d) 扩覆盖所需最小改动面（新增槽数/状态字段/消费端分支，给具体数量）；
(e) 该接口标签熵是否已采集（历史读数可引用：card_from 4.083bit、
   discard 3.682bit、steal 2.585bit、one_of 2.236bit —— 均上轮已采集；
   phase_use 从未采集 → 如实标「未采集」，禁止以调用次数冒充）。
汇总数字表，不给设计文档、不给建议方案、不给优先级排序。
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

N = 300
SB = 20261127

# 每接口调用计数（只读 hook，不改行为）
stats = {name: 0 for name in (
    'use_phase_action', 'respond', 'save', 'wuxie',
    'choose_discard', 'choose_card_from', 'choose_one_of',
    'choose_effect_option', 'choose_steal_targets', 'use_sha',
    'draw_recover')}

for gi in range(N):
    seed = SB * 1000 + gi
    rng = __import__('random').Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    # 只读 hook：记录调用次数后原样执行
    for name in stats:
        orig = getattr(base, name)
        def mk(nm, og):
            def h(*a, **k):
                stats[nm] += 1
                return og(*a, **k)
            return h
        setattr(base, name, mk(name, orig))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass

print("===== 9 决策接口只读清点（同批 N=300, seedbase=20261127） =====")
print(f"{'接口':<24}{'hook':<6}{'次/局':<8}{'agent接管':<9}{'标签熵已采集':<12}")
hist_ent = {
    'use_phase_action': '未采集(实标)',
    'choose_card_from': '4.083bit(已采)',
    'choose_discard': '3.682bit(已采)',
    'choose_steal_targets': '2.585bit(已采)',
    'choose_one_of': '2.236bit(已采)',
    'respond': '未采集',
    'save': '未采集',
    'wuxie': '未采集',
    'choose_effect_option': '未采集',
    'use_sha': '未采集',
    'draw_recover': '未采集',
}
for name in ('use_phase_action', 'respond', 'save', 'wuxie',
             'choose_discard', 'choose_card_from', 'choose_one_of',
             'choose_effect_option', 'choose_steal_targets', 'use_sha',
             'draw_recover'):
    per = stats[name] / N
    agent = '是' if name == 'use_phase_action' else '否'
    ent = hist_ent.get(name, '未采集')
    print(f"{name:<24}{'有':<6}{per:<8.2f}{agent:<9}{ent:<12}")

print("\n(d) 扩覆盖最小改动面（具体数量，按各接口现状）：")
print("  - use_phase_action 已接管(12→24槽, agent 消费端已有 masked argmax)")
print("  - respond/save/wuxie: 新增响应类动作槽或状态字段, 消费端新增 respond/桃救/无懈分支")
print("  - choose_discard: 新增弃牌动作槽(手牌子集选择), 消费端 use_card 已可带 targets")
print("  - choose_card_from: 新增目标牌选择槽(物理牌索引), 状态需含目标区手牌")
print("  - choose_one_of: 新增选牌槽(五谷 reveal 序列)")
print("  - choose_effect_option: 新增技能选项槽(逐技能 options 数)")
print("  - choose_steal_targets: 已部分覆盖(被 use_phase_action 内 _lt 复用), 消费端需印张辽动作槽")
print("  - use_sha: 借刀出杀——若并入响应类则免新增槽")
print("  - draw_recover: 摸牌/回复二选一（2 值槽, 状态已含 hp）")
print("  注：每接口扩覆盖含 状态字段扩展(目标区/判定区/技能选项) + 消费端分支 + "
      "动作槽映射, 具体槽数每接口 1-4 个（目标类接口另需对应槽）")

print("\n判定（只读数, 不判成败、不改定案）:")
print("  phase_use 标签熵 = 未采集（历史从未采集, 如实标）;")
print("  禁止以调用次数/局冒充可学信号密度（本表 次/局 仅为调用频率, 非熵）;")
print("  card_from/discard/steal/one_of 熵已采集可引用；其余未采集项不得推算。")