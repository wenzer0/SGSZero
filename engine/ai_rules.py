# -*- coding: utf-8 -*-
"""
engine/ai_rules.py — 移植自「AI优化」的决策数值表（斗地主子集）

来源：engine/AI决策规则提取-第1部分.md（extension.js 精读）。

注意：这些是"常量/打分表"，做 AI 决策的输入；
真正的决策流程在 ai.py（出牌/响应/无懈/救人），本文件只提供数值与函数。

斗地主模式要点（从第1部分确认的简化）：
- 无身份局态度学习；attitude 就是 zhu/fan 同阵营+10/敌-10
- 地主保护走"卡牌决策"（残血不挨 AOE / 无懈看地主），非态度层
"""

# ------------------------------------------------------------------
# 1) 出牌优先级（get.order = info.ai.order，源码精确值）
#    核心报告：game.js:65153 查 info.ai.order；卡牌数据 card/standard.js + extra.js。
#    数值越高越优先用。注意：这些是"标准包"定义；AI优化 扩展在此基础上 ±（如
#    huogong 9.2、tiesuo 7、决斗5、万箭=杀+0.5）。
# ------------------------------------------------------------------
CARD_ORDER = {
    # 锦囊（源码 order）
    'wuzhong': 7.2,       # 无中生有（high value draw）
    'shunshou': 7.5,      # 顺手牵羊（能拿牌）
    'guohe': 9.0,         # 过河拆桥（拆高价值）
    'nanman': 9.0,        # 南蛮入侵（AOE）
    'wanjian': 9.0,       # 万箭齐发（AOE）
    'juedou': 5.0,        # 决斗
    'tiesuo': 7.0,        # 铁索连环（AI优化 +update）
    'huogong': 9.2,       # 火攻（AI优化 固定高优）
    'wugu': 3.0,          # 五谷丰登
    'taoyuan': 11.0,      # 桃园结义（源码 order 11，队友受伤时）
    # 延时
    'lebu': 1.0,          # 乐不思蜀
    'shandian': 1.0,      # 闪电
    'bingliang': 1.0,     # 兵粮寸断
    # 基本
    'sha': 3.05,          # 杀（源码 order 3.05；属性杀横置链 3.1/3）
    'jiu': 3.25,          # 酒 = 杀+0.2（AI优化）
    'tao': 2.0,           # 桃（源码 order 2；pretao 5）
    'shan': 3.0,          # 闪（源码 order 3，但基本不打出去）
    # 装备（兜底 order=8+equipValue/20，先穿）
    'equip': 8.5,         # 装备一般先穿（高 order 符合"先穿装再行动"）
}

# ------------------------------------------------------------------
# 2) 存牌价值（aiUseful，第1部分 §四）
#    AI 决定"这张牌留着值不值"——弃牌/制衡/是否打出去时用。
# ------------------------------------------------------------------
def keep_value(player, card, rng):
    """评估一张牌对 player 的"留用价值"，越高越留着。"""
    name = card.name
    if name == 'wuxie':
        # 血>=3 时无懈+1（L1824）
        v = 8.0 + (1.0 if player.hp >= 3 else 0.0)
    elif name == 'tao':
        # 桃价值随可救队友需求（简化：受伤自己高，队友1血更高）
        v = 5.0
        if player.hp < player.maxHp:
            v += 3.0
        v += 2.0  # 桃+5（L1824）
    elif name == 'jiu':
        v = 3.0
    elif name == 'shan':
        # 闪 useful [7,5.1,2] 且八卦/仁王×0.8、卖血×0.57（L8981-8995 简化）
        v = 6.0
        if player.getEquip('equip2'):
            v *= 0.8
    elif name == 'sha':
        v = 4.0
    elif name == 'lebu' or name == 'bingliang' or name == 'binglinchengxia':
        # 有效延时锦囊，有乐/兵时无懈+3（L2334）
        v = 4.0
    elif name == 'wuzhong':
        v = 4.0
    else:
        v = 2.0
    # 弃牌阶段保护（L2334-2357 shyg_Discard_key：保桃/无懈/酒）
    return v


# ------------------------------------------------------------------
# 3) 目标选择：拆/顺 三区打分（第1部分 §五 lib.aiyh.ai.discard）
#    check=[手牌, 装备, 判定区]：敌给出权、友扣权
# ------------------------------------------------------------------
def discard_target_score(player, target):
    """拆/顺目标打分：分数越高越值得拆。简化自 L8713-8762。"""
    if target is None:
        return -99
    # 敌我方向
    same = (target.identity == player.identity)
    dir_w = 1.3 if not same else -1.3   # 敌 1.3 / 友 -1.3
    # 三区
    hand_n = target.countCards('h')
    equip_n = target.countCards('e')
    judge_n = target.countCards('j')
    s = 0.0
    s += hand_n * dir_w
    # 装备：武器影响攻击，防具保命（敌 2.5 权）
    s += equip_n * (2.5 if not same else -2.5)
    # 判定区：贴乐/贴兵中 → 拆了帮目标（友负权），敌有乐/闪电更不想拆？简化
    s += judge_n * (0.5 if not same else 1.0)   # 拆敌判区也值（闪电）
    # 白银狮子：拆掉让队友回血（低优先级）
    for e in target.equips.values():
        if e.name == 'baiyin':
            s += (-1.0 if not same else 0.5)
    return s


# ------------------------------------------------------------------
# 4) 杀目标倾向（简化自 changbiao.check L7847-7865 的目标排序）
#    引擎用 attitude + 剩牌 + 血量即可；高价值目标优先。
# ------------------------------------------------------------------
def sha_target_score(player, target, game):
    """对 player 而言，target 作为杀目标的价值（越高越该打）。"""
    if target is None or not target.alive:
        return -99
    score = 0.0
    # 敌我
    if target.identity != player.identity:
        score += 10.0
        # 农民优先打地主
        if target.identity == 'zhu':
            score += 3.0
    else:
        score -= 10.0
        return score
    # 低血优先
    score += (target.maxHp - target.hp) * 2.0
    # 手牌少 = 好打（没闪）
    score += max(0, 4 - target.countCards('h')) * 1.0
    # 有闪/防具降权（简化：数闪？引擎没有精确闪信息，用手牌+八卦）
    if target.getEquip('equip2'):
        score -= 2.0
    return score


# ------------------------------------------------------------------
# 5) 免伤/砍不动标签（第1部分 §三 _shyg_qjAi）
#    引擎侧：target 有这些装备/技能时，某些伤害该"别打"。
# ------------------------------------------------------------------
def cannot_damage(game, attacker, target, card):
    """返回 True 表示"这张牌对这个目标打不动，别浪费"。"""
    if not target or not target.alive:
        return True
    name = card.name if card else None
    nature = getattr(card, 'nature', None) or []
    armor = target.getEquip('equip2')
    weapon = attacker.getEquip('equip1')
    # 藤甲：无属性杀打不动（除非青釭/朱雀/贯石）
    if armor and armor.name == 'tengjia':
        if name == 'sha' and not nature:
            if weapon and weapon.name in ('qinggang', 'zhuque'):
                return False
            return True
        if 'fire' in nature:
            return False  # 火杀打藤甲反而是好目标（火伤+1，AI 该打），不算打不动
    # 仁王盾：黑杀打不动
    if armor and armor.name == 'renwang':
        if name == 'sha' and card and card.color == 'black':
            if weapon and weapon.name == 'qinggang':
                return False
            return True
    # 白银狮子：普通伤害减成（不算打不动，但低效——由伤害值处理）
    # 免伤技能标签（nodamage/nothunder/nofire）引擎当前用 skill 名近似：
    return False