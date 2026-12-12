# -*- coding: utf-8 -*-
"""
src/train/state_value.py — 局面分计算器（价值网弱监督标签）

给每个记录算一个"局面价值"标量 v(s) ∈ [0,1]，表示"这个局面对我方（出牌者）
有多好"。作为价值网络的回归标签（弱监督；RL 阶段换成引擎胜负真监督）。

公式（可解释启发式，三国杀常识）：
  score = 0.35*hand_asset + 0.30*hp_self - 0.20*avg_hp_enemy + 0.10*equip_diff + 0.05*hand_diff

每项归一化到 [0,1]：
- hand_asset: 手牌 v 求和归一（含特权信号；训练标签用，推理不可见）
- hp_self: 自己 hp / maxHp（clamp 0..1）
- avg_hp_enemy: 敌方平均 hp/maxHp
- equip_diff: (自己装备数 - 敌平均装备数) 归一
- hand_diff: (自己手牌数 - 敌平均手牌数) 归一

注意：这是"我们自己定义的弱监督信号"，不是从源码提取的规则——
数值组合依据三国杀常识，权重的合理性靠消融实验验证（这正是论文里
"弱监督双网"的方法部分）。
"""


def state_score(rec):
    """返回局面分 v(s) ∈ [0,1]，越大对出牌者越有利。"""
    st = rec.get("state") or {}
    hp = st.get("hp")
    maxhp = st.get("maxHp") or max(1, hp or 1)
    hand = st.get("hand") or []
    equips = st.get("equips") or []
    others = st.get("others") or []

    # 1) 手牌资产（v 特权信号）
    v_sum = 0.0
    for c in hand:
        if isinstance(c, dict):
            v = c.get("v")
            if isinstance(v, (int, float)):
                v_sum += max(0, min(v, 10)) / 10.0
            else:
                v_sum += 0.5  # 无 v：按中性
        else:
            v_sum += 0.5
    max_hand_asset = max(1, len(hand))  # 归一基准
    hand_asset = v_sum / max_hand_asset  # [0,1]

    # 2) 自己血量比
    hp_self = (hp / maxhp) if (hp is not None and maxhp) else 0.5
    hp_self = max(0.0, min(1.0, hp_self))

    # 3) 敌方平均血量比（敌血越少对我越好 → 扣分项，值越小越好→ 用 1-hp）
    eps = 1e-6
    if others:
        avg_e_hp = sum(max(0.0, min(1.0, (o.get('hp') or 0) /
                                     max(1, (o.get('maxHp') or 1))))
                        for o in others if o.get('alive', True)) / len(others)
    else:
        avg_e_hp = 0.5
    enemy_weak = 1.0 - avg_e_hp   # 敌弱 = 对我好

    # 4) 装备优势
    my_eq = len(equips)
    avg_eq = sum(len(o.get('equips') or []) for o in others) / max(1, len(others))
    equip_diff = max(0.0, min(1.0, 0.5 + 0.25 * (my_eq - avg_eq)))

    # 5) 手牌数优势
    my_h = len(hand)
    avg_h = sum((o.get('handCount') or 0) for o in others) / max(1, len(others))
    hand_diff = max(0.0, min(1.0, 0.5 + 0.1 * (my_h - avg_h)))

    score = (0.35 * hand_asset
             + 0.30 * hp_self
             + 0.20 * enemy_weak
             + 0.10 * equip_diff
             + 0.05 * hand_diff)
    return max(0.0, min(1.0, score))


if __name__ == '__main__':
    import json, sys, random
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    # 冒烟：统计一批真实记录的局面分分布
    random.seed(0)
    rows = []
    with open('data_v10/source_full.jsonl', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= 2000:
                break
    scores = [state_score(r) for r in rows]
    print(f"局面分分布（2000条）: min {min(scores):.2f} max {max(scores):.2f} "
          f"mean {sum(scores)/len(scores):.2f}")
    # 展示两条
    for r in rows[:2]:
        print(f"  actor={r['state'].get('name')} hp={r['state'].get('hp')} "
              f"手牌v={[c.get('v') for c in (r['state'].get('hand') or []) if isinstance(c,dict)][:4]} "
              f"score={state_score(r):.2f}")