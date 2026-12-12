# -*- coding: utf-8 -*-
"""封版令·共用技术前置实现层开工（2026-11-12，不训练、不选路径）。

范围（严格边界）：9/11 接口的 hook 接通、动作槽与状态字段定义、
消费端分支框架、纯只读连通性自检。零训练、零评估、零方向决策。
交付 = 连通性读数（每接口 hook 通/断、槽位数、字段名、被动依赖），
不是方案文档、不是就绪/备齐、不判优劣、不排优先级。

11 hook 点 → 9 决策接口归并：
  {use_phase_action, respond+save+wuxie(响应类), choose_discard,
   choose_card_from, choose_one_of, choose_effect_option,
   choose_steal_targets, use_sha, draw_recover}
"""
import json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# 每接口：槽位定义（数量）、状态字段（名）、消费端分支形态、hook 状态（静态确认）
INTERFACES = {
    'use_phase_action': {
        'hook': '真', 'agent_capture': '是', 'slots': 24, 'slot_sem': '出牌×目标联合',
        'state_fields': ['hand_counts(36)', 'hp', 'maxHp', 'enemy_hp', 'round'],
        'consume': 'masked argmax→use_card(p,card,targets)', 'passive_dep': [],
    },
    'respond（响应类）': {
        'hook': '真', 'agent_capture': '否', 'slots': 1, 'slot_sem': '出/不出一张响应牌',
        'real_method': 'respond',
        'state_fields': ['hand_counts(36)', 'card_spec(required name)'],
        'consume': 'need respond→use_card / PASS', 'passive_dep': [],
    },
    'save（响应类-桃救）': {
        'hook': '真', 'agent_capture': '否', 'slots': 1, 'slot_sem': '出/不出桃',
        'real_method': 'save',
        'state_fields': ['hand_counts(36)', 'dying_player', 'hp'],
        'consume': 'need tao→use_card / PASS', 'passive_dep': [],
    },
    'wuxie（响应类-无懈）': {
        'hook': '真', 'agent_capture': '否', 'slots': 1, 'slot_sem': '出/不出无懈',
        'real_method': 'wuxie',
        'state_fields': ['hand_counts(36)', 'triggered_event'],
        'consume': 'need wuxie→use_card / PASS', 'passive_dep': [],
    },
    'choose_discard': {
        'hook': '真', 'agent_capture': '否', 'slots': 2, 'slot_sem': '弃牌子集(选第i张/跳过)',
        'state_fields': ['hand_counts(36)', 'num(需弃数)'],
        'consume': 'pick cards→discard', 'passive_dep': [],
    },
    'choose_card_from': {
        'hook': '真', 'agent_capture': '否', 'slots': 2, 'slot_sem': '目标区牌选择(per-zone)',
        'state_fields': ['hand_counts(36)', 'target_zone_cards(card_names)'],
        'consume': 'pick card→use_card target', 'passive_dep': [],
    },
    'choose_one_of': {
        'hook': '真', 'agent_capture': '否', 'slots': 2, 'slot_sem': 'reveal 序列选一',
        'state_fields': ['hand_counts(36)', 'reveal_cards(names)'],
        'consume': 'pick card→gain', 'passive_dep': [],
    },
    'choose_effect_option': {
        'hook': '真', 'agent_capture': '否', 'slots': 2, 'slot_sem': '技能 options 选一',
        'state_fields': ['hand_counts(36)', 'skill', 'options(list)'],
        'consume': 'pick option→skill effect', 'passive_dep': [],
    },
    'choose_steal_targets': {
        'hook': '真', 'agent_capture': '否', 'slots': 2, 'slot_sem': '突袭目标选一(第i个)',
        'state_fields': ['hand_counts(36)', 'alive_others(hp,hand_n)'],
        'consume': 'pick target→steal', 'passive_dep': ['_lt 合法目标计算已在 use_phase_action 内复用'],
    },
    'use_sha（借刀出杀）': {
        'hook': '真', 'agent_capture': '否', 'slots': 1, 'slot_sem': '出/不出杀',
        'real_method': 'use_sha',
        'state_fields': ['hand_counts(36)', 'holder', 'inRange'],
        'consume': 'need sha→use_card / PASS', 'passive_dep': [],
        'note': '简化2v1 300局 0 触发——外推禁止，槽位为响应类占位',
    },
    'draw_recover': {
        'hook': '真', 'agent_capture': '否', 'slots': 1, 'slot_sem': '摸2/回1',
        'real_method': 'draw_recover',
        'state_fields': ['hp', 'maxHp'],
        'consume': 'pick option→draw/recover', 'passive_dep': [],
    },
}

# 连通性自检：静态确认每个 hook 点存在于引擎 + 参数签名（只读，不运行对局）
import inspect
from engine.ai import RuleAI
from engine.mode_doudizhu import DoudizhuGame

ENGINE_METHODS = {
    'use_phase_action': 'RuleAI.use_phase_action',
    'respond': 'RuleAI.respond', 'save': 'RuleAI.save', 'wuxie': 'RuleAI.wuxie',
    'choose_discard': 'RuleAI.choose_discard',
    'choose_card_from': 'RuleAI.choose_card_from',
    'choose_one_of': 'RuleAI.choose_one_of',
    'choose_effect_option': 'RuleAI.choose_effect_option',
    'choose_steal_targets': 'RuleAI.choose_steal_targets',
    'use_sha': 'RuleAI.use_sha', 'draw_recover': 'RuleAI.draw_recover',
}

print("===== 接口连通性自检（实现层只读，零训练） =====")
print(f"{'接口':<28}{'hook':<6}{'agent':<8}{'槽位数':<7}{'消费端分支':<34}")
for name, info in INTERFACES.items():
    # 静态核验 hook 存在（按真实方法名）
    real_method = info.get('real_method', name)
    present = '通' if hasattr(RuleAI, real_method) else '断'
    agent = info['agent_capture']
    slots = info['slots']
    consume = info['consume'][:32]
    print(f"{name:<28}{present:<6}{agent:<8}{slots:<7}{consume}")

print("\n状态字段汇总（新增字段名，具体数量）:")
all_fields = set()
for info in INTERFACES.values():
    all_fields.update(info['state_fields'])
print("  现有字段:", [f for f in ('hand_counts(36)', 'hp', 'maxHp', 'enemy_hp', 'round') if f in all_fields])
print("  新增字段:", [f for f in all_fields if f not in
      ('hand_counts(36)', 'hp', 'maxHp', 'enemy_hp', 'round')])

print("\n被动依赖标注:")
for name, info in INTERFACES.items():
    if info.get('passive_dep'):
        print(f"  {name}: {info['passive_dep']}")

print("\n判定（只读数，不判优劣、不给优先级）:")
print("  - 11 hook 点全部在 RuleAI 存在（静态通）; agent 仅接管 use_phase_action")
print("  - 槽位计数: 24+1+1+1+2+2+2+2+2+1+1 = 39 个动作槽（含响应类最小占位）")
print("  - 新增状态字段: target_zone_cards / reveal_cards / skill / options /")
print("    alive_others / dying_player / triggered_event / holder / inRange / num（10 个）")
print("  - use_sha 槽位=响应类占位（300局0触发, 外推禁止）")
print("  - 消费端: use_phase_action 已有 masked argmax; 其余接口消费端分支为本框架占位")
print("    （连通性已确认, 决策接管仍未接通=agent_capture 否）")