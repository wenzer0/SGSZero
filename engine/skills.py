# -*- coding: utf-8 -*-
"""
engine/skills.py — 技能系统：触发器框架 + 31将技能

依据 engine/规则事实表_v2.md 第三节（30+1将技能，全部源码提取）+ 兵临模式实测。
设计：技能 = {"triggers": {...}, "fn": callable(game, player, ev)}
每将技能用独立函数实现，注册进 SKILLS 表；viewAs/主动技能由统一入口调用。

v3 变更：
- viewAs 框架：find_view_as / consume_view（武圣/倾国/奇袭/国色/龙胆/急救）
- 主动技能：制衡/苦肉/青囊/结姻/离间/反间/仁德/急节/樊城（try_activate 分派）
- 空城目标过滤：invalid_target（AI 与结算层都用）
- 兵尽 binglin_bingjin（第15轮起 phaseEnd 每角色失去1体力）
- 城池技能：襄阳（额外阶段）/江陵（加目标/多刀）/樊城（永久伤害+1）
- 裸衣（少摸1+伤害+1，锁定技）/突袭/克己按当前回合判定
- 引擎整体决策入口 ai_option（choose_effect_option）
"""

from collections import Counter


# ------------------------------------------------------------------
# 触发匹配器：技能声明要监听哪些时机 + 过滤条件
# ------------------------------------------------------------------
from . import attitude as _att  # 敌我好感
def invoke(game, player, trig_name, ev):
    """在 trig_name 时机，检查 player 的所有技能并执行匹配的。"""
    for sid in list(player.skills) + [t for t in player.temp_skills]:
        spec = SKILLS.get(sid)
        if not spec:
            continue
        trig = spec.get('triggers')
        if trig is None:
            continue  # 常驻 mod 型技能，不走 trigger
        if trig == '*':
            pass
        elif isinstance(trig, (list, tuple)):
            if trig_name not in trig:
                continue
        elif isinstance(trig, dict):
            matches = False
            for scope, names in trig.items():
                if scope == 'player' and ev.get('player') is player and trig_name in names:
                    matches = True
                elif scope == 'source' and ev.get('source') is player and trig_name in names:
                    matches = True
                elif scope == 'global' and trig_name in names:
                    matches = True
            if not matches:
                continue
        else:
            if trig != trig_name:
                continue
        if spec.get('filter') and not spec['filter'](game, player, ev):
            continue
        if spec.get('forced') or spec.get('direct'):
            spec['fn'](game, player, ev)
        else:
            if spec.get('check') and spec['check'](game, player, ev):
                spec['fn'](game, player, ev)


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------
def _val(c):
    """简单牌价值（弃牌/制衡用）。"""
    if c.name in ('shan', 'tao', 'wuxie'):
        return 3
    if c.name in ('sha', 'wuzhong', 'juedou', 'nanman', 'wanjian', 'guohe', 'shunshou', 'taoyuan'):
        return 2
    return 1


def invalid_target(game, attacker, t):
    """目标合法性过滤：空城（无手牌不能成为杀/决斗目标，L1222-1256）。"""
    if not t.alive:
        return True
    if 'kongcheng' in t.skills and t.countCards('h') == 0:
        return True
    return False


# ------------------------------------------------------------------
# viewAs：返回 ([实体牌], 虚拟牌) 或 None
# ------------------------------------------------------------------
VIEWAS = [
    # (技能id, 可转成的牌, 过滤条件, 可选牌区)
    ('wusheng', 'sha',   lambda c: c.color == 'red',    'he'),   # 武圣：红色手牌/装备当杀
    ('longdan', 'shan',  lambda c: c.name == 'sha',     'h'),    # 龙胆：杀当闪
    ('longdan', 'sha',   lambda c: c.name == 'shan',    'h'),    # 龙胆：闪当杀
    ('qingguo', 'shan',  lambda c: c.color == 'black',  'h'),    # 倾国：黑色手牌当闪
    ('qixi',    'guohe', lambda c: c.color == 'black',  'he'),   # 奇袭：黑色手牌/装备当过河
    ('guose',   'lebu',  lambda c: c.suit == 'diamond', 'he'),   # 国色：方片牌当乐
    ('jijiu',   'tao',   lambda c: c.color == 'red',    'h'),    # 急救：红牌当桃（回合外）
]


def find_view_as(game, p, as_name):
    """把 p 的牌按技能转化为 as_name 虚拟牌。返回 ([实体牌], 虚拟牌) 或 None。"""
    for sid, asn, filt, area in VIEWAS:
        if asn != as_name or sid not in p.skills:
            continue
        for c in p.getPosCards(area):
            if filt(c):
                return ([c], game.make_virtual_card(as_name, c))
    return None


def consume_view(game, p, phys):
    """消耗转化用的实体牌（移出手牌/装备区进弃牌堆）。"""
    for c in phys:
        if c in p.hand:
            p.hand.remove(c)
        else:
            p.equips = {k: v for k, v in p.equips.items() if v is not c}
        game.discard.append(c)
    game.lost_hand_card(p)


# ------------------------------------------------------------------
# 主动技能（出牌阶段，AI 按优先级逐个 try）返回是否成功发动
# ------------------------------------------------------------------
def try_activate(game, p, sid):
    """尝试发动主动技能（限1次类技能记入 turn_flags.act_used）。"""
    if sid not in p.skills:
        return False
    used = p.turn_flags.setdefault('act_used', set())
    if sid not in ('kurou',) and sid in used:
        return False
    fn = ACTIVES.get(sid)
    if fn is None:
        return False
    if not fn(game, p):
        return False
    if sid not in ('kurou',):
        used.add(sid)
    if game.recorder is not None:
        game.record('chooseControl', p, sid, {'index': 0, 'opts': [sid]})
    return True


# ---- 制衡（L1545-1567）：弃任意张摸等量 ----
def _act_zhiheng(game, p):
    junk = [c for c in p.hand if _val(c) < 2]
    if not junk:
        return False
    n = len(junk)
    for c in junk:
        p.hand.remove(c)
        game.discard.append(c)
    game.lost_hand_card(p)
    p.hand.extend(game.draw_top(n))
    return True


# ---- 苦肉（L1675-1697）：失去1体力摸2（不限次数，AI 控血）----
def _act_kurou(game, p):
    if p.hp <= 2 or p.hp > p.maxHp:
        return False
    game.lose_hp(p, 1, source=p)
    if p.alive:
        p.hand.extend(game.draw_top(2))
    return True


# ---- 青囊（L2119-2145）：弃1张令一名角色回1 ----
def _act_qingnang(game, p):
    wounded = [q for q in game.alive_players()
               if q.identity == p.identity and q.hp < q.maxHp]
    if not wounded or p.countCards('h') < 2:
        return False
    wounded.sort(key=lambda q: q.hp)
    c = min(p.hand, key=_val)
    p.hand.remove(c)
    game.discard.append(c)
    game.lost_hand_card(p)
    game.recover(wounded[0], 1)
    return True


# ---- 结姻（L1939-1975）：弃2张，你与一名已受伤男性各回1 ----
def _act_jieyin(game, p):
    if p.countCards('h') < 2:
        return False
    mates = [q for q in game.alive_players()
             if q is not p and q.identity == p.identity
             and getattr(q, 'gender', 'male') == 'male' and q.hp < q.maxHp]
    if not mates:
        return False
    cards = sorted(p.hand, key=_val)[:2]
    for c in cards:
        p.hand.remove(c)
        game.discard.append(c)
    game.lost_hand_card(p)
    game.recover(p, 1)
    game.recover(mates[0], 1)
    return True


# ---- 离间（L2283-2326）：弃1张，令一男角色视为对另一男角色用决斗 ----
def _act_lijian(game, p):
    if p.countCards('h') == 0:
        return False
    males = [q for q in game.alive_players()
             if q is not p and getattr(q, 'gender', 'male') == 'male']
    if p.identity == 'zhu':
        # 地主：让两个农民互斗（谁输都利地主）
        if len(males) < 2:
            return False
        A, B = males[0], males[1]
    else:
        zhu = next((q for q in males if q.identity == 'zhu'), None)
        partner = next((q for q in males if q.identity != 'zhu'), None)
        if zhu is None or partner is None:
            return False
        # 队友杀多才打：让队友对地主用决斗（地主先响应，杀少者受伤）
        zhu_sha = sum(1 for c in zhu.hand if c.name == 'sha')
        pa_sha = sum(1 for c in partner.hand if c.name == 'sha')
        if pa_sha < zhu_sha:
            return False
        A, B = partner, zhu
    c = min(p.hand, key=_val)
    p.hand.remove(c)
    game.discard.append(c)
    game.lost_hand_card(p)
    _duel(game, A, B)
    return True


def _duel(game, A, B):
    """A 视为对 B 使用决斗（离间，不可无懈）。B 先响应。"""
    from .cards import Card
    card = Card('juedou', 'spade', 1, cid=-1)
    current, other = B, A
    guard = 0
    while guard < 100:
        guard += 1
        if game.over or not current.alive or not other.alive:
            return
        acted = game.ask_respond(current, {'name': 'sha'}, prompt='离间：请打出【杀】')
        if not acted:
            game.damage(current, 1, source=other, card=card)
            return
        current, other = other, current


# ---- 反间（L1713-1758）：目标选花色，获你1张手牌，花色不同受1伤 ----
def _act_fanjian(game, p):
    if not p.hand:
        return False
    es = _att.best_targets(game, p)
    if not es:
        return False
    t = sorted(es, key=lambda q: q.hp)[0]
    suits = ['heart', 'diamond', 'spade', 'club']
    counts = Counter(c.suit for c in p.hand)
    declared = max(suits, key=lambda s: counts.get(s, 0))  # 目标AI：声明p手里最多的花色
    diff = [c for c in p.hand if c.suit != declared]
    give = diff[0] if diff else p.hand[0]
    p.hand.remove(give)
    t.hand.append(give)
    if give.suit != declared:
        game.damage(t, 1, source=p)
    return True


# ---- 仁德（L859-956）：把任意张手牌给其他角色，第2张起回复1 ----
def _act_rende(game, p):
    if p.identity == 'zhu':
        return False  # 地主没有队友，给牌无意义
    mates = [q for q in game.alive_players() if q is not p and q.identity == p.identity]
    if not mates:
        return False
    junk = [c for c in p.hand if _val(c) < 2]
    if len(junk) < 2:
        return False
    if p.hp >= p.maxHp and len(junk) < 3:
        return False
    n = min(len(junk), max(2, len(p.hand) - 1))  # 至少留1张
    m = mates[0]
    given = junk[:n]
    for c in given:
        p.hand.remove(c)
        m.hand.append(c)
    if len(given) >= 2:
        game.recover(p, 1)  # 第2张起回复1
    return True


# ---- 急节（L2434-2472）：看牌堆底1张交给一名角色 ----
def _act_xinfu_jijie(game, p):
    if not game.pile:
        return False
    c = game.pile.pop(0)  # 堆底=列表头
    mates = [q for q in game.alive_players() if q is not p and q.identity == p.identity]
    dest = mates[0] if mates else p
    dest.hand.append(c)
    return True


# ---- 樊城（L2053-2100）：限定技，永久 杀/非杀 伤害+1 ----
def _act_fancheng(game, p):
    if 'zhuSkill_fancheng' not in p.skills or p.identity != 'zhu' or p.bonus.get('fc_done'):
        return False
    sha_cnt = sum(1 for c in p.hand if c.name == 'sha')
    opt = 'zhuSkill_fancheng0' if sha_cnt >= 2 else 'zhuSkill_fancheng1'
    if opt not in p.skills:
        p.skills.append(opt)
    p.bonus['fc_done'] = True
    return True


ACTIVES = {
    'zhiheng': _act_zhiheng,
    'kurou': _act_kurou,
    'qingnang': _act_qingnang,
    'jieyin': _act_jieyin,
    'lijian': _act_lijian,
    'fanjian': _act_fanjian,
    'rende': _act_rende,
    'xinfu_jijie': _act_xinfu_jijie,
    'zhuSkill_fancheng': _act_fancheng,
}


# ------------------------------------------------------------------
# AI 决策入口（choose_effect_option）
# ------------------------------------------------------------------
def ai_option(game, p, skill, options):
    if skill == 'yaowu':
        return 'recover' if p.hp < p.maxHp else 'draw'
    if skill == 'binglinchengxia':
        if p.equips:
            return 'discard_equip' if len(p.equips) <= 1 else 'damage'
        return 'damage'
    if skill == 'zhuSkill_jiangling':
        return '加目标' if game.alive_count() >= 3 else '多刀'
    if skill == 'zhuSkill_xiangyang':
        # 手里有可出的牌（杀/锦囊/装备/受伤时的桃/可转化的红黑牌）→ 出牌阶段；否则摸牌补牌
        def _playable(c):
            if c.name == 'shan':
                return False
            if c.cardtype == 'equip':
                return True
            if c.cardtype == 'trick' or c.name in ('sha', 'juedou', 'nanman', 'wanjian',
                                                   'wuzhong', 'guohe', 'shunshou', 'wugu',
                                                   'taoyuan', 'binglinchengxia'):
                return True
            if c.name == 'tao':
                return p.hp < p.maxHp
            return False
        playable = any(_playable(c) for c in p.hand)
        return '出牌阶段' if playable else '摸牌阶段'
    if skill == 'zhuSkill_fancheng':
        return '杀' if sum(1 for c in p.hand if c.name == 'sha') >= 2 else '其他'
    return options[0]


# ==================================================================
# 31将技能实现
# ==================================================================

# ============ 曹操 ============
def _jianxiong(game, p, ev):
    """奸雄（L303-323）：受到伤害后获得造成伤害的牌。"""
    if ev.get('player') is p:
        card = ev.get('card')
        if card and getattr(card, 'cid', 0) != -1:  # 虚拟牌不入手
            if card in game.discard:
                game.discard.remove(card)
            p.hand.append(card)


def _hujia(game, p, ev):
    """护驾（L235-302）主公技：需出闪时令魏势力代出。简化：跳过。"""


# ============ 司马懿 ============
def _fankui(game, p, ev):
    """反馈（L324-346）：受到伤害后，获得伤害来源一张牌。"""
    src = ev.get('source')
    if ev.get('player') is p and src and src.alive and src.countCards('he') > 0:
        c = game.choose_card_from(src, p, area='he', force=True, prompt='反馈：获得伤害来源一张牌')
        if c:
            if c in src.hand:
                src.hand.remove(c)
            else:
                src.equips = {k: v for k, v in src.equips.items() if v is not c}
            p.hand.append(c)


def _guicai(game, p, ev):
    """鬼才（L347-410）global judge：判定牌生效前可打一张手牌代替。"""
    if ev.get('result') is None:
        return
    if p.countCards('h') == 0:
        return
    r = ev['result']
    card = r.get('card')
    if not card:
        return
    # 简化：用第一张手牌替换判定牌（AI 激进，见 HANDOFF 已知问题）
    rep = p.hand[0]
    p.hand.remove(rep)
    game.discard.append(card)
    r['card'] = rep
    r['name'] = rep.name
    r['number'] = rep.number
    r['suit'] = rep.suit
    r['color'] = rep.color


# ============ 夏侯惇 ============
def _ganglie(game, p, ev):
    """刚烈（L411-453）：受到伤害后判定，非红桃则来源弃2牌或受1伤。"""
    src = ev.get('source')
    if ev.get('player') is not p or not src:
        return
    r = game.judge(p, judge_fn=lambda c: -1 if c.color == 'red' else 2)
    if r.get('bool') is True:  # 非红桃
        discarded = game.choose_to_discard(src, 2, area='he', prompt='刚烈：弃置两张牌')
        if len(discarded) < 2:
            game.damage(src, 1, source=p)


# ============ 张辽 ============
def _tuxi(game, p, ev):
    """突袭（L503-541）：摸牌阶段改获至多2名其他角色各1张手牌。"""
    if ev.get('player') is not p:
        return
    others = [q for q in game.alive_players() if q is not p and q.countCards('h') > 0]
    if not others:
        return
    targets = game.choose_steal_targets(p)
    if targets:
        p.turn_flags['tuxi_draw0'] = True
        p.turn_flags['tuxi_targets'] = targets


# ============ 许褚 ============
def _luoyi(game, p, ev):
    """裸衣（L542-573，锁定技）：摸牌阶段少摸1，本回合杀/决斗伤害+1。"""
    if ev.get('player') is p and not ev.get('card'):
        p.turn_flags['luoyi'] = True
    elif ev.get('source') is p:
        card = ev.get('card')
        if card and card.name in ('sha', 'juedou') and ev.get('player') is not p:
            ev['num'] = ev.get('num', 1) + 1


# ============ 郭嘉 ============
def _tiandu(game, p, ev):
    """天妒（L574-594）：自己的判定牌生效后获得之。"""
    if ev.get('player') is p:
        r = ev.get('result') or {}
        card = r.get('card')
        if card and card in game.discard:
            game.discard.remove(card)
            p.hand.append(card)


def _yiji(game, p, ev):
    """遗计（L595-697）：受到伤害后，每点伤害看牌堆顶2张分配。"""
    if ev.get('player') is p:
        num = max(1, ev.get('num', 1))
        for _ in range(num):
            cards = game.draw_top(2)
            wounded = [q for q in game.alive_players()
                       if q.identity == p.identity and q.hp < q.maxHp]
            dest = p
            if wounded:
                wounded.sort(key=lambda q: q.hp)
                if wounded[0].hp < p.hp:
                    dest = wounded[0]
            for c in cards:
                dest.hand.append(c)


# ============ 甄姬 ============
def _luoshen(game, p, ev):
    """洛神（L698-745）：准备阶段判定，黑则获得并继续，直到红。"""
    if ev.get('player') is p:
        got = []
        guard = 0
        while guard < 50:
            guard += 1
            if game.over:
                break
            r = game.judge(p, judge_fn=lambda c: 1.5 if c.color == 'black' else -1)
            if r.get('bool') is True:
                card = r['card']
                if card in game.discard:
                    game.discard.remove(card)
                    got.append(card)
            else:
                break
        p.hand.extend(got)


def _qingguo(game, p, ev):
    """倾国（L809-858）：黑色手牌当闪。viewAs（find_view_as）。"""


# ============ 刘备 ============
def _rende(game, p, ev):
    """仁德（L859-956）：主动技能（try_activate）。"""


def _jijiang(game, p, ev):
    """激将（L957-1049）主公技：需出杀时蜀势力代出。简化：跳过。"""


# ============ 关羽 ============
def _wusheng(game, p, ev):
    """武圣（L1050-1086）：红色手牌/装备当杀。viewAs。"""


# ============ 张飞 ============
def _paoxiao(game, p, ev):
    """咆哮（L1121-1147）：锁定技，杀无次数限制（sha_use_limit 查 skills 表）。"""


# ============ 诸葛亮 ============
def _guanxing(game, p, ev):
    """观星（L1149-1221）：准备阶段看顶X张置于顶/底。近似：原序放回堆顶。"""
    if ev.get('player') is p:
        num = min(5, game.alive_count())
        cards = game.draw_top(num)
        if cards:
            for c in reversed(cards):
                game.pile.append(c)


def _kongcheng(game, p, ev):
    """空城（L1222-1256）：锁定技，无手牌时不能成为杀/决斗目标（invalid_target）。"""
    p.bonus['kongcheng'] = (p.countCards('h') == 0)


# ============ 赵云 ============
def _longdan(game, p, ev):
    """龙胆（L1257-1332）：闪当杀、杀当闪。viewAs。"""


# ============ 马超 ============
def _tieji(game, p, ev):
    """铁骑（L1354-1390）：用杀指定目标后判定，红则此杀不可被闪避。"""
    if ev.get('target') is None:
        return
    card = ev.get('card')
    if not card or card.name != 'sha':
        return
    target = ev['target']
    r = game.judge(p, judge_fn=lambda c: 2 if c.color == 'red' else -0.5)
    if r.get('bool') is True:
        parent = ev.get('ev') or {}
        parent.setdefault('direct_hit_targets', []).append(target)


# ============ 黄月英 ============
def _jizhi(game, p, ev):
    """集智（L1391-1407）：使用锦囊摸1。"""
    if ev.get('player') is p and ev.get('card') and ev['card'].cardtype in ('trick', 'delay'):
        p.hand.extend(game.draw_top(1))


def _qicai(game, p, ev):
    """奇才（L1469-1476）：锁定技，锦囊无距离限制（引擎距离简化已覆盖）。"""


# ============ 孙权 ============
def _zhiheng(game, p, ev):
    """制衡（L1545-1567）：主动技能。"""


# ============ 甘宁 ============
def _qixi(game, p, ev):
    """奇袭（L1641-1655）：黑色手牌/装备当过河。viewAs。"""


# ============ 吕蒙 ============
def _keji(game, p, ev):
    """克己（L1656-1674）：本回合未用/出杀，跳过弃牌阶段。"""
    if ev.get('player') is not p:
        return
    cur = p.history[-1] if p.history else {}
    used = cur.get('useCard', [])
    resp = cur.get('respond', [])
    used_sha = any(getattr(c, 'name', None) == 'sha' for c in used)
    resp_sha = any(getattr(c, 'name', None) == 'sha' for c in resp)
    if not used_sha and not resp_sha:
        p.skip_discard = True


# ============ 黄盖 ============
def _kurou(game, p, ev):
    """苦肉（L1675-1697）：主动技能。"""


# ============ 周瑜 ============
def _yingzi(game, p, ev):
    """英姿（L1698-1712，锁定技）：摸牌阶段多摸1。"""
    if ev.get('player') is p:
        p.turn_flags['yingzi'] = True


def _fanjian(game, p, ev):
    """反间（L1713-1758）：主动技能。"""


# ============ 大乔 ============
def _guose(game, p, ev):
    """国色（L1759-1775）：方片牌当乐。viewAs。"""


def _liuli(game, p, ev):
    """流离（L1776-1862）：成为杀目标时弃1牌转移。简化：跳过。"""


# ============ 陆逊 ============
def _lianying(game, p, ev):
    """连营（L1871-1900）：失去最后手牌后摸1（core.lost_hand_card 钩子）。"""


# ============ 孙尚香 ============
def _xiaoji(game, p, ev):
    """枭姬（L1901-1938）：失去装备摸2（core.lost_equip_card 钩子）。"""


def _jieyin(game, p, ev):
    """结姻（L1939-1975）：主动技能。"""


# ============ 华佗 ============
def _qingnang(game, p, ev):
    """青囊（L2119-2145）：主动技能。"""


def _jijiu(game, p, ev):
    """急救（L2146-2185）：回合外红色牌当桃。viewAs（ai.save 中调用）。"""


# ============ 吕布 ============
def _wushuang_sha(game, p, ev):
    """无双·杀（L2195-2222）：杀需2张闪。"""
    if ev.get('player') is p and ev.get('card') and ev['card'].name == 'sha':
        req = ev.setdefault('shanRequired', {})
        for t in (ev.get('targets') or []):
            req[t.id] = 2


def _wushuang_jd(game, p, ev):
    """无双·决斗：决斗中对方需连续打出2张杀（effects.resolve_juedou 读取）。"""


# ============ 貂蝉 ============
def _lijian(game, p, ev):
    """离间（L2283-2326）：主动技能。"""


def _biyue(game, p, ev):
    """闭月（L2327-2335）：结束阶段摸1。"""
    if ev.get('player') is p:
        p.hand.extend(game.draw_top(1))


# ============ 华雄 ============
def _yaowu(game, p, ev):
    """耀武（L2349-2375）：红色杀对你造成伤害时，来源回1或摸1。"""
    if ev.get('player') is p and ev.get('card') and ev['card'].color == 'red' \
            and ev['card'].name == 'sha':
        src = ev.get('source')
        if src and src.alive:
            nxt = game.choose_effect_option(src, 'yaowu', ['recover', 'draw'])
            if nxt == 'recover':
                game.recover(src, 1)
            else:
                src.hand.extend(game.draw_top(1))


# ============ 袁术 ============
def _rewangzun(game, p, ev):
    """妄尊（L149-194）：任一角色准备阶段（其hp>你）你摸1；若是地主再摸1并降其手牌上限。"""
    target = ev.get('player')
    if target is not None and target is not p and target.hp > p.hp:
        p.hand.extend(game.draw_top(1))
        if target.identity == 'zhu':
            p.hand.extend(game.draw_top(1))
            target.bonus['rewangzun2'] = target.bonus.get('rewangzun2', 0) + 1


def _retongji(game, p, ev):
    """同疾（L195-234）：杀的目标可弃1张把杀转移给你。简化：跳过。"""


# ============ 李典 ============
def _xunxun(game, p, ev):
    """恂恂（refresh L13864）：摸牌阶段看顶4张置2顶/2底。近似：原序放回堆顶。"""
    if ev.get('player') is p:
        cards = game.draw_top(4)
        if cards:
            for c in reversed(cards):
                game.pile.append(c)


def _xinwangxi(game, p, ev):
    """忘隙（refresh L1119）：造成/受到伤害后与对方各摸1。"""
    if ev.get('player') is p:
        other = ev.get('source')
    elif ev.get('source') is p:
        other = ev.get('player')
    else:
        return
    if not other or other is p or not other.alive:
        return
    p.hand.extend(game.draw_top(1))
    if other.alive:
        other.hand.extend(game.draw_top(1))


# ============ 徐庶 ============
def _zhuhai(game, p, ev):
    """诛害（refresh L13643）：受伤角色结束阶段时可对其用杀。简化：跳过。"""


# ============ 伊籍 ============
def _xf_jijie(game, p, ev):
    """急节（L2434）：出牌阶段限1次，看牌堆底1张给一名角色。主动技能。"""


def _xf_jiyuan(game, p, ev):
    """集媛（L2473-2509）：有人濒死时选目标使其摸1张。"""
    if not p.alive:
        return
    mates = [q for q in game.alive_players() if q.identity == p.identity]
    dest = mates[0] if mates else p
    dest.hand.extend(game.draw_top(1))


# ============ 裴秀 ============
def _peixiu_xingtu(game, p, ev):
    """行图（mobile.js L79）：使用牌记录点数。近似：跳过。"""


def _peixiu_juezhi(game, p, ev):
    """爵制：弃至少2张获得点数牌。简化：跳过。"""


# ==================================================================
# 兵临城下模式技能（地主/全局）
# ==================================================================
def _bingjin(game, p, ev):
    """兵尽（L1954-1963）：第15轮起 phaseEnd 每角色失去1体力。"""
    if ev.get('player') is p and getattr(game, 'GAME_MODE', '') == 'binglin' \
            and game.roundNumber > 14:
        game.lose_hp(p, 1, source=None)


def _xiangyang(game, p, ev):
    """襄阳（L1965-1979）：回合结束时获得一个额外的摸牌或出牌阶段。"""
    if ev.get('player') is not p or p.identity != 'zhu':
        return
    opt = game.choose_effect_option(p, 'zhuSkill_xiangyang', ['摸牌阶段', '出牌阶段', '取消'])
    if opt == '摸牌阶段':
        game.do_draw_phase(p)
    elif opt == '出牌阶段':
        game.do_use_phase(p)


def _jiangling_choose(game, p, ev):
    """江陵（L1981-1994）：出牌阶段开始时选 加目标/多刀。"""
    if ev.get('player') is not p or p.identity != 'zhu':
        return
    opt = game.choose_effect_option(p, 'zhuSkill_jiangling', ['加目标', '多刀', '取消'])
    if opt == '加目标':
        p.turn_flags['jiangling_add'] = True
        if 'zhuSkill_jiangling0' not in p.skills:
            p.skills.append('zhuSkill_jiangling0')
    elif opt == '多刀':
        p.turn_flags['no_sha_limit'] = True


def _jiangling_add(game, p, ev):
    """江陵·加目标（L1996-2043）：单目标杀/锦囊增加一个目标。"""
    if ev.get('player') is not p or not p.turn_flags.get('jiangling_add'):
        return
    card = ev.get('card')
    if not card:
        return
    if card.name != 'sha' and card.cardtype != 'trick':
        return
    targets = ev.get('targets') or []
    if len(targets) != 1:
        return
    cand = [q for q in game.alive_players() if q is not p and q not in targets]
    if not cand:
        return
    es = [q for q in cand if _att.is_enemy(game, p, q)]
    targets.append(es[0] if es else cand[0])


def _fancheng0(game, p, ev):
    """樊城·杀（L2072-2086）：因杀对其他角色造成的伤害+1。"""
    if ev.get('source') is p and ev.get('player') is not p:
        card = ev.get('card')
        if card and card.name == 'sha':
            ev['num'] = ev.get('num', 1) + 1


def _fancheng1(game, p, ev):
    """樊城·其他（L2087-2100）：渠道不为杀的伤害+1。"""
    if ev.get('source') is p and ev.get('player') is not p:
        card = ev.get('card')
        if not card or card.name != 'sha':
            ev['num'] = ev.get('num', 1) + 1


# ============ 地主技能（非兵临模式用；兵临 setup 不添加）============
def _feiyang(game, p, ev):
    """飞扬（doudizhu L2294-2317）：判定阶段开始时，弃2手牌弃判定区1张。"""
    if ev.get('player') is p and p.identity == 'zhu':
        if p.countCards('j') > 0 and p.countCards('h') > 1:
            to_discard = game.choose_to_discard(p, 2, area='h', prompt='飞扬：弃置两张手牌')
            for c in to_discard:
                if c in p.hand:
                    p.hand.remove(c)
                    game.discard.append(c)
            if p.judge_area:
                cj = game.choose_one_of(p, p.judge_area, prompt='飞扬：弃置判定区一张牌')
                if cj in p.judge_area:
                    p.judge_area.remove(cj)
                    game.discard.append(cj)


def _bahu_draw(game, p, ev):
    """跋扈（L2318-2333）：地主准备阶段摸1张（非兵临模式）。"""
    if ev.get('player') is p and p.identity == 'zhu':
        p.hand.extend(game.draw_top(1))


# ------------------------------------------------------------------
# 注册表
# ------------------------------------------------------------------
SKILLS = {
    # 曹操
    'jianxiong': {'triggers': {'player': ['damageEnd']}, 'fn': _jianxiong, 'forced': True},
    'hujia': {'triggers': '*', 'fn': _hujia},
    # 司马懿
    'fankui': {'triggers': {'player': ['damageEnd']}, 'fn': _fankui},
    'guicai': {'triggers': {'global': ['judge']}, 'fn': _guicai},
    # 夏侯惇
    'ganglie': {'triggers': {'player': ['damageEnd']}, 'fn': _ganglie},
    # 张辽
    'tuxi': {'triggers': {'player': ['phaseDrawBegin1']}, 'fn': _tuxi, 'forced': True},
    # 许褚
    'luoyi': {'triggers': {'player': ['phaseDrawBegin1'], 'source': ['damageBegin2']},
              'fn': _luoyi, 'forced': True},
    # 郭嘉
    'tiandu': {'triggers': {'player': ['judge']}, 'fn': _tiandu, 'forced': True},
    'yiji': {'triggers': {'player': ['damageEnd']}, 'fn': _yiji, 'forced': False},
    # 甄姬
    'luoshen': {'triggers': {'player': ['phaseZhunbeiBegin']}, 'fn': _luoshen, 'forced': True},
    'qingguo': {'triggers': '*', 'fn': _qingguo},
    # 刘备（仁德主动/激将跳过）
    'rende': {'triggers': '*', 'fn': _rende},
    'jijiang': {'triggers': '*', 'fn': _jijiang},
    # 关羽
    'wusheng': {'triggers': '*', 'fn': _wusheng},
    # 张飞
    'paoxiao': {'triggers': '*', 'fn': _paoxiao, 'forced': True},
    # 诸葛亮
    'guanxing': {'triggers': {'player': ['phaseZhunbeiBegin']}, 'fn': _guanxing, 'forced': True},
    'kongcheng': {'triggers': '*', 'fn': _kongcheng, 'forced': True},
    # 赵云
    'longdan': {'triggers': '*', 'fn': _longdan},
    # 马超
    'mashu': {'triggers': '*', 'fn': lambda g, p, e: None, 'forced': True},
    'tieji': {'triggers': {'player': ['useCardToPlayered']}, 'fn': _tieji},
    # 黄月英
    'jizhi': {'triggers': {'player': ['useCard']}, 'fn': _jizhi, 'forced': True},
    'qicai': {'triggers': '*', 'fn': _qicai, 'forced': True},
    # 孙权
    'zhiheng': {'triggers': '*', 'fn': _zhiheng},
    'jiuyuan': {'triggers': '*', 'fn': lambda g, p, e: None, 'forced': True},
    # 甘宁
    'qixi': {'triggers': '*', 'fn': _qixi},
    # 吕蒙
    'keji': {'triggers': {'player': ['phaseDiscardBegin']}, 'fn': _keji, 'forced': True},
    # 黄盖
    'kurou': {'triggers': '*', 'fn': _kurou},
    # 周瑜
    'yingzi': {'triggers': {'player': ['phaseDrawBegin2']}, 'fn': _yingzi, 'forced': True},
    'fanjian': {'triggers': '*', 'fn': _fanjian},
    # 大乔
    'guose': {'triggers': '*', 'fn': _guose},
    'liuli': {'triggers': '*', 'fn': _liuli},
    # 陆逊
    'qianxun': {'triggers': '*', 'fn': lambda g, p, e: None, 'forced': True},
    'lianying': {'triggers': '*', 'fn': _lianying, 'forced': True},
    # 孙尚香
    'xiaoji': {'triggers': '*', 'fn': _xiaoji, 'forced': True},
    'jieyin': {'triggers': '*', 'fn': _jieyin},
    # 华佗
    'qingnang': {'triggers': '*', 'fn': _qingnang},
    'jijiu': {'triggers': '*', 'fn': _jijiu},
    # 吕布
    'wushuang1': {'triggers': {'player': ['useCardToPlayered']}, 'fn': _wushuang_sha, 'forced': True},
    'wushuang2': {'triggers': '*', 'fn': _wushuang_jd, 'forced': True},
    # 貂蝉
    'lijian': {'triggers': '*', 'fn': _lijian},
    'biyue': {'triggers': {'player': ['phaseJieshuBegin']}, 'fn': _biyue, 'forced': True},
    # 华雄
    'yaowu': {'triggers': {'player': ['damageBegin3']}, 'fn': _yaowu, 'forced': True},
    # 袁术
    'rewangzun': {'triggers': {'global': ['phaseZhunbeiBegin']}, 'fn': _rewangzun, 'forced': True},
    'retongji': {'triggers': '*', 'fn': _retongji, 'forced': True},
    # 李典
    'xunxun': {'triggers': {'player': ['phaseDrawBegin1']}, 'fn': _xunxun, 'forced': True},
    'xinwangxi': {'triggers': {'player': ['damageEnd'], 'source': ['damageEnd']},
                  'fn': _xinwangxi, 'forced': False},
    # 徐庶
    'zhuhai': {'triggers': '*', 'fn': _zhuhai, 'forced': False},
    'qianxin': {'triggers': '*', 'fn': lambda g, p, e: None, 'forced': False},
    # 伊籍
    'xinfu_jijie': {'triggers': '*', 'fn': _xf_jijie},
    'xinfu_jiyuan': {'triggers': {'global': ['dying']}, 'fn': _xf_jiyuan, 'forced': False},
    # 裴秀
    'xingtu': {'triggers': '*', 'fn': _peixiu_xingtu, 'forced': True},
    'juezhi': {'triggers': '*', 'fn': _peixiu_juezhi, 'forced': False},
    # 兵临模式
    'binglin_bingjin': {'triggers': {'global': ['phaseEnd']}, 'fn': _bingjin, 'forced': True},
    'zhuSkill_xiangyang': {'triggers': {'player': ['phaseEnd']}, 'fn': _xiangyang, 'direct': True},
    'zhuSkill_jiangling': {'triggers': {'player': ['phaseUseBegin']}, 'fn': _jiangling_choose, 'direct': True},
    'zhuSkill_jiangling0': {'triggers': {'player': ['useCard2']}, 'fn': _jiangling_add, 'direct': True},
    'zhuSkill_fancheng': {'triggers': {}, 'fn': lambda g, p, e: None, 'forced': True},
    'zhuSkill_fancheng0': {'triggers': {'source': ['damageBegin2']}, 'fn': _fancheng0, 'forced': True},
    'zhuSkill_fancheng1': {'triggers': {'source': ['damageBegin2']}, 'fn': _fancheng1, 'forced': True},
    # 非兵临模式地主技（兵临 setup 不添加；飞扬/跋扈源码 filter 也排除兵临）
    'feiyang': {'triggers': {'player': ['phaseJudgeBegin']}, 'fn': _feiyang, 'forced': False, 'direct': True},
    'bahu': {'triggers': {'player': ['phaseZhunbeiBegin']}, 'fn': _bahu_draw, 'forced': True},
}