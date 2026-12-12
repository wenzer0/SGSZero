# -*- coding: utf-8 -*-
"""P77 表示升级（2026-11-15 批准）：补 RuleAI 出牌判据状态维。

feats_global_r 8 → 22 维：
  原 8：hp, maxHp, hand, round, pile, n_enemy, be_led, own_turn
  +① sha_used_this_turn（本回合已出杀数）
  +② 装备子类型：武器攻击范围(0=无)、防具 one-hot 4(八卦/仁王/藤甲/白银)、
     马 one-hot 2(+1 马/equip3、-1 马/equip4)
  +③ 距离关系：到每敌人(p.distanceTo 'attack')，2 槽封顶
  +④ 保留/战略过意图：攻击范围内敌人数、hejsx>0 可拆敌人数、
     决斗防自杀可用(juedou_ok)、可装装备可用(eq_avail)
tgt_feats_r 5 → 6 维/目标位：合法、hp、maxHp、seat、手牌数、距我攻击距离。
DIM = 451 + 22 + 11×3×6 = 671。
"""
import numpy as np
from p21_common import seq_encode, DIM451
from full_dqn import _lt

DIMP77 = DIM451 + 22 + 11 * 3 * 6        # 451 + 22 + 198 = 671

ARMOR_ORDER = ['bagua', 'renwang', 'tengjia', 'baiyin']
HP_ORDER = ['equip3', 'equip4']           # +1 马 / -1 马


def feats_global_p77(g, p):
    be_led = be_bing = 0.0
    jz = getattr(p, 'judge', None)
    if isinstance(jz, dict):
        for v in jz.values():
            nm = getattr(v, 'name', '') if v is not None else ''
            if nm == 'lebu':
                be_led = 1.0
            elif nm == 'bingliang':
                be_bing = 1.0
    own_turn = 1.0 if getattr(g, 'current', p).identity == 'zhu' else 0.0
    enemies = [q for q in g.alive_players() if q.identity != 'zhu']
    enemies_sorted = sorted(enemies, key=lambda q: q.seat)
    base = np.array([p.hp, p.maxHp, len(p.hand or []), g.roundNumber,
                     len(g.pile) if hasattr(g, 'pile') else 0,
                     len(enemies), be_led, own_turn], dtype=np.float64)
    # ① sha_used_this_turn
    sha_used = 0.0
    try:
        sha_used = float(g.sha_used_this_turn(p))
    except Exception:
        cur = getattr(p, 'history', [])
        if cur:
            sha_used = float(sum(1 for c in cur[-1].get('useCard', [])
                                 if getattr(c, 'name', None) == 'sha'))
    # ② 装备子类型
    wep = p.weaponName()
    wrange = float(p.getAttackRange()) if wep else 0.0
    armor_onehot = np.zeros(len(ARMOR_ORDER))
    armor = p.getEquip('equip2')
    if armor is not None and armor.name in ARMOR_ORDER:
        armor_onehot[ARMOR_ORDER.index(armor.name)] = 1.0
    hp_onehot = np.zeros(len(HP_ORDER))
    for i, st in enumerate(HP_ORDER):
        if p.getEquip(st) is not None:
            hp_onehot[i] = 1.0
    # ③ 距离关系（attack 距离口径）
    dists = np.zeros(2)
    for i, q in enumerate(enemies_sorted[:2]):
        try:
            dists[i] = float(p.distanceTo(q, 'attack'))
        except Exception:
            dists[i] = 99.0
    # ④ 保留/战略过意图
    in_range = float(sum(1 for q in enemies_sorted if p.inRange(q)))
    removable = float(sum(1 for q in enemies_sorted if q.countCards('hejsx') > 0))
    my_sha = float(sum(1 for c in p.hand if c.name == 'sha'))
    juedou_ok = 1.0 if (my_sha >= 1 or
                        any(q.countCards('h') <= 1 for q in enemies_sorted)) else 0.0
    eq_avail = 0.0
    for c in p.hand:
        if getattr(c, 'cardtype', None) == 'equip':
            st = c.subtype
            old = p.equips.get(st)
            if old is None or old.name != c.name:
                eq_avail = 1.0
                break
    strat = np.array([in_range, removable, juedou_ok, eq_avail])
    return np.concatenate([base,
                           np.array([sha_used]),
                           np.array([wrange]), armor_onehot, hp_onehot,
                           dists, strat]).astype(np.float64)


def tgt_feats_p77(g, p, c):
    """6 维×槽×目标位：合法、hp、maxHp、seat、手牌数、距我攻击距离。"""
    out = np.zeros(3 * 6, dtype=np.float64)
    if c.name not in ('sha', 'juedou', 'guohe', 'shunshou'):
        return out
    tgs = _lt(g, p, c)
    if not tgs:
        return out
    for j, tq in enumerate(tgs[:3]):
        try:
            d = float(p.distanceTo(tq, 'attack'))
        except Exception:
            d = 99.0
        out[j * 6:(j + 1) * 6] = [1.0, float(tq.hp), float(tq.maxHp),
                                  float(tq.seat),
                                  float(len(tq.hand or [])), d]
    return out


def encode_p77(g, p, cards, focus_c=None):
    base = seq_encode(g, p, 1)[0]
    gd = feats_global_p77(g, p)
    slots = np.zeros(11 * 3 * 6, dtype=np.float64)
    ordered = list(cards[:11])
    if focus_c is not None:
        ordered = [focus_c] + [c for c in ordered if c is not focus_c]
    for k, c in enumerate(ordered[:11]):
        slots[k * 18:(k + 1) * 18] = tgt_feats_p77(g, p, c)
    return np.concatenate([base, gd, slots]).astype(np.float32)