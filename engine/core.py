# -*- coding: utf-8 -*-
"""
engine/core.py — 轻量引擎核心：游戏状态、回合、结算链

依据 engine/规则事实表_v2.md 第四部分（game.js 全量提取）：
- 回合流程：phaseZhunbei→phaseJudge→phaseDraw→phaseUse→phaseDiscard→phaseJieshu（L15820/16017）
- 使用牌链：useCard→useCard1/yingbian/useCard2/useCard→per目标useCardTo*→牌content（L19142）
- 响应：sha 让目标 chooseToUse 闪（standard.js L113-151）
- 伤害：damage→damageBegin1-4→changeHp(-num)→hp<=0→dying（L20755/20862）
- 濒死：dying→_save 求救（用桃）→救活或 die（L21020/34617/21064）
- 距离：get.distance（L61959）
- 判定：judge（L21340）
- 摸牌：draw / washCard（L19926/35986）
- 手牌上限=当前体力（L29070），弃牌 needsToDiscard（L29427）

设计：纯逻辑、无 DOM；技能通过 trigger 点接入（skills.py 注册）；
每步可被 AI 策略回调接管（ai.py）。
"""

import random
from collections import Counter

from .cards import Card, build_binglin_deck, SUIT_CN, NUMBER_CN


# ------------------------------------------------------------------
# 常量
# ------------------------------------------------------------------
# 阶段顺序（phase_new L15824）
PHASE_LIST = ['phaseZhunbei', 'phaseJudge', 'phaseDraw', 'phaseUse', 'phaseDiscard', 'phaseJieshu']

# 位置区
POS_HAND = 'h'       # 手牌
POS_EQUIP = 'e'      # 装备
POS_JUDGE = 'j'      # 判定区
POS_PILE = 'p'       # 牌堆
POS_DISCARD = 'd'    # 弃牌堆


class EngineError(Exception):
    pass


# ------------------------------------------------------------------
# Player
# ------------------------------------------------------------------
class Player:
    def __init__(self, pid, seat, name):
        self.id = pid
        self.seat = seat            # 座位号 0..2
        self.name = name            # 武将id（斗地主农民单将/地主双将时是列表）
        self.identity = None        # 'zhu' 地主 / 'fan' 农民
        self.hp = 0
        self.maxHp = 0
        self.hand = []              # 手牌
        self.equips = {}            # subtype -> Card（每类一张）
        self.judge_area = []        # 判定区（延时锦囊）
        self.alive = True
        self.turned_over = False
        self.linked = False
        self.bonus = {}             # 额外标记（杀次数等，由技能用）

        # 回合统计
        self.stat = {'damage': 0, 'damaged': 0, 'kill': 0}
        # 本回合历史（getHistory 等价简化）
        self.history = []           # 每回合一个 dict: {'useCard':[], 'respond':[], 'useSkill':[], 'lose':[], 'gain':[]}
        self.skills = []            # 常驻技能id
        self.temp_skills = {}       # 临时技能id -> 到期阶段
        self.marks = Counter()      # mark（技能用）
        self.turn_flags = {}        # 本回合标志（每回合开始清空；技能/摸牌修正用）

    def link(self):
        """Toggle chain state."""
        self.linked = not self.linked
        self.skip_discard = False   # 克己：跳过弃牌阶段
        self.dying = False

    # ---- 生命 ----
    def isAlive(self):
        return self.alive

    def isDying(self):
        return self.alive and self.hp <= 0

    def update(self):
        """血量变动后调用（引擎里有它来钳制范围，UI 版会刷新显示，这里只需钳制）。"""
        if self.hp < 0:
            self.hp = 0
        if self.hp > self.maxHp:
            self.hp = self.maxHp

    def getPosCards(self, area):
        """按区取牌。area 可含多字符如 'he' 'hejsx'。"""
        out = []
        for a in area:
            if a == 'h':
                out.extend(self.hand)
            elif a == 'e':
                out.extend(self.equips.values())
            elif a == 'j':
                out.extend(self.judge_area)
        return out

    def countCards(self, area):
        return len(self.getPosCards(area))

    def hasSkill(self, sid):
        if sid in self.skills:
            return True
        died = PHASE_LIST[PHASE_LIST.index('phaseJieshu') + 1] if False else None
        return sid in self.temp_skills  # 临时技能在到期前有效

    def getEquip(self, subtype):
        return self.equips.get(subtype)

    def hasWeapon(self):
        return self.getEquip('equip1') is not None

    def weaponName(self):
        w = self.getEquip('equip1')
        return w.name if w else None

    # 手牌上限 = 当前体力（getHandcardLimit L29070）；妄尊对地主-1
    def getHandcardLimit(self):
        return max(0, self.hp - self.bonus.get('rewangzun2', 0))

    def needsToDiscard(self):
        return max(0, self.countCards('h') - self.getHandcardLimit())

    # ---- 攻击范围（getAttackRange L28980）----
    def getAttackRange(self):
        w = self.weaponName()
        return attack_range_from_cards(w)

    # ---- 距离（get.distance L61959 简化：环距+坐骑+攻击范围）----
    def distanceTo(self, other, method=''):
        return distance(self, other, method)

    def inRange(self, other):
        """other 是否在本角色攻击范围内（杀的目标判定，L22582）。"""
        if self == other:
            return False
        r = self.getAttackRange()
        if r < 1:
            return False
        return self.distanceTo(other, 'attack') <= r

    # ---- 本回合历史 ----
    def _curHist(self):
        if not self.history:
            self.history.append({'useCard': [], 'respond': [], 'useSkill': [], 'lose': [], 'gain': []})
        return self.history[-1]

    def recordUseCard(self, card):
        self._curHist()['useCard'].append(card)

    def recordRespond(self, card):
        self._curHist()['respond'].append(card)

    def getHistory(self, key):
        """整局历史（采集质检 Bug1 修正：遍历所有回合而非只当前回合）。"""
        out = []
        for h in self.history:
            out.extend(h.get(key, []))
        return out

    # ---- 展示 ----
    def __repr__(self):
        return f'<P{self.seat} {self.name} hp={self.hp}/{self.maxHp} {"死" if not self.alive else ""}>'


def attack_range_from_cards(weapon_name):
    from .cards import attack_range_for
    return attack_range_for(weapon_name)


# ------------------------------------------------------------------
# 距离（get.distance L61959 + 坐骑 + 攻击范围）
# ------------------------------------------------------------------
def seat_distance(game, a, b):
    """座位环距：沿 nextSeat 单向数（跳过死亡），取双向较短。"""
    if a == b:
        return 0
    n = game.alive_count()
    if n <= 1:
        return 0
    # 顺时针
    dist1 = 0
    cur = a
    while True:
        cur = game.next_player(cur)
        dist1 += 1
        if cur == b:
            break
        if dist1 > n:
            return n
    return min(dist1, n - dist1)  # 最短环距（L61991-61995 简化：3人局 n=3）


def distance(a, b, method=''):
    """get.distance 简化版：基础环距 + 马调整 + 攻击范围调整。
    method='attack' 时含攻击范围（= 基础 + 防御方马的干扰再与攻击范围比较）。"""
    from . import core  # 避免循环
    game = a._game
    if a == b:
        return 0
    if not a.alive or not b.alive:
        return 10 ** 9
    n = seat_distance(game, a, b)
    # m: 攻击距离 = 基础 + (from 的 -1马 减距) - (to 的 +1马 加距)
    m = n
    # from 的 -1马(equip4): globalFrom -1 → 距离-1
    f_hp2 = a.getEquip('equip4')
    if f_hp2:
        m -= 1
    # to 的 +1马(equip3): globalTo +1 → 距离+1
    t_hp1 = b.getEquip('equip3')
    if t_hp1:
        m += 1
    # 马超马术（L1333-1339）：锁定技，你计算与其他角色的距离-1
    if 'mashu' in a.skills:
        m -= 1
    if method == 'attack':
        return m
    if method == 'global':
        return m
    # 默认：攻击范围判定已在 inRange 用 'attack'
    return max(1, n)  # L62043-62045


# ------------------------------------------------------------------
# Game
# ------------------------------------------------------------------
class Game:
    def __init__(self, rng=None, deck=None):
        self.rng = rng or random.Random()
        self.deck = deck if deck is not None else build_binglin_deck()
        self.pile = list(self.deck)   # 摸牌堆
        self.rng.shuffle(self.pile)
        self.discard = []       # 弃牌堆
        self.players = []       # 存活+死亡都在这里（带 alive 标记）
        self.zhu = None         # 地主
        self.roundNumber = 0
        self.current = None     # 当前回合角色
        self.phase = None
        self.over = False
        self.winner = None      # 'zhu' / 'fan'
        self.stall = False      # True = game ended by round cap fallback
        self.shuffle_count = 0
        self.bonusNum = 0       # 叫地主倍率
        self.events = []        # 事件栈（调试）
        self.phase_counter = 0  # 全局阶段计数（采集数据用，一直递增）

    # ---- 初始化 ----
    def add_player(self, name, seat, hp, maxHp, identity):
        p = Player(len(self.players), seat, name)
        p.hp = hp
        p.maxHp = maxHp
        p.identity = identity
        p._game = self
        self.players.append(p)
        return p

    def alive_count(self):
        return sum(1 for p in self.players if p.alive)

    def alive_players(self):
        return [p for p in self.players if p.alive]

    def next_player(self, p):
        """下一个存活角色（座位顺序，跳过死亡）。"""
        idx = self.players.index(p)
        n = len(self.players)
        for i in range(1, n + 1):
            cand = self.players[(idx + i) % n]
            if cand.alive:
                return cand
        return p

    # ---- 牌堆 ----
    def shuffle_pile(self):
        """washCard（L35986）：弃牌堆并回牌堆、洗乱。"""
        self.shuffle_count += 1
        self.pile.extend(self.discard)
        self.discard = []
        self.rng.shuffle(self.pile)

    def draw_top(self, n=1):
        """摸牌（get.cards L60346）：摸前空则洗牌，仍空则平局。"""
        out = []
        for _ in range(n):
            if not self.pile:
                self.shuffle_pile()
                if not self.pile:
                    # 牌堆耗尽仍无 → 平局
                    self.over = True
                    self.winner = None
                    return out
            out.append(self.pile.pop())
        return out

    def discard_cards(self, cards):
        self.discard.extend(cards)

    # ================================================================
    # 回合循环（phaseLoop L15091 + phase_new L15820）
    # ================================================================
    def phaseLoop(self, start=None, max_rounds=60):
        cur = start if start else self.players[0]
        while not self.over:
            self.current = cur
            self.run_player_phase(cur)
            if self.over:
                break
            nxt = self.next_player(cur)
            # 轮数判定：座位回绕（L15830-15857）
            if nxt.seat < cur.seat or (nxt == cur):
                self.roundNumber += 1
                if self.roundNumber > max_rounds:
                    # safety valve: no dirty games; resolve a concrete winner + stall flag
                    self.over = True
                    self.stall = True
                    self._resolve_stall()
                    break
                self.trigger('roundStart', None)
                # 注意：源码 checkResult 只在死亡时触发（doudizhu.js L1913 dieAfter）；
                # 兵临"第3轮起地主活即地主胜"同样只在死亡事件时结算。
            cur = nxt

    def _resolve_stall(self):
        """Round-cap fallback: decide a concrete winner by alive-count and hp.
        Priority: landlord dead -> farmers win; only landlord alive -> landlord wins;
        both alive -> compare total farmer hp vs landlord hp."""
        if not self.zhu or not self.zhu.alive:
            self.winner = 'fan'
            return
        alive = [p for p in self.players if p.alive]
        farmers = [p for p in alive if p.identity == 'fan']
        if not farmers:
            self.winner = 'zhu'   # 农民全灭 = 真杀光了，地主赢（唯一合法胜法）
            return
        # 修改（2026-11-05）：stall 一律判农民赢。
        # 旧判罚（farmer_total >= landlord_hp 判 fan）开"不杀死也能赢"的路：
        # 保血龟缩到轮上限 → 地主血多判地主赢 → RL 被明确奖励钻空子（v6 3/3 stall 全赢）。
        # 地主胜利条件 = 杀光农民；没杀光 = 没赢。判罚与目标必须一致。
        self.winner = 'fan'

    def run_player_phase(self, p):
        p.history.append({'useCard': [], 'respond': [], 'useSkill': [], 'lose': [], 'gain': []})
        p.turn_flags = {}
        p.skip_discard = False
        for ph in PHASE_LIST:
            if self.over or not p.alive:
                break
            self.phase = ph
            if ph == 'phaseZhunbei':
                self.do_zhunbei(p)
            elif ph == 'phaseJudge':
                self.do_judge_phase(p)
            elif ph == 'phaseDraw':
                self.do_draw_phase(p)
            elif ph == 'phaseUse':
                self.do_use_phase(p)
            elif ph == 'phaseDiscard':
                self.do_discard_phase(p)
            elif ph == 'phaseJieshu':
                self.do_jieshu_phase(p)
        self.phase = None
        # phaseEnd（L1954-1963 兵尽触发点：回合结束阶段末尾）
        if p.alive and not self.over:
            self.trigger('phaseEnd', {'player': p})

    # ---- 各阶段 ----
    def do_zhunbei(self, p):
        self.trigger('phaseZhunbeiBegin', p)

    def do_judge_phase(self, p):
        # 判定区每张延时锦囊依次判定（L16052-16122）
        self.trigger('phaseJudgeBegin', p)
        for card in list(p.judge_area):
            if not p.alive:
                break
            self.judge_delay(card, p)
        self.trigger('phaseJudgeAfter', p)

    def do_draw_phase(self, p):
        # phaseDraw: num=2（L24571-24576）；英姿+1 / 裸衣-1 / 突袭改0
        num = 2
        self.trigger('phaseDrawBegin1', p)
        self.trigger('phaseDrawBegin2', p)
        if p.turn_flags.get('yingzi'):
            num += 1
        if p.turn_flags.get('luoyi'):
            num -= 1
        if p.turn_flags.get('tuxi_draw0'):
            num = 0
        num = max(0, num)
        cards = self.draw_top(num)
        for c in cards:
            p.hand.append(c)
        # 突袭：摸牌数归0后，获得至多2名角色各1张手牌（L503-541）
        for t in list(p.turn_flags.get('tuxi_targets', [])):
            if not p.alive or self.over:
                break
            if t and t.alive and t.countCards('h') > 0:
                c = t.hand.pop(self.rng.randrange(len(t.hand)))
                p.hand.append(c)
                p.getHistory('gain').append(c)
        self.trigger('phaseDrawAfter', p)

    def do_use_phase(self, p):
        self.trigger('phaseUseBegin', p)
        # 出牌阶段：交给 AI/玩家策略循环出牌，直到 pass。
        # 安全阀：单回合出牌上限（连营/观星类循环理论上可持续刷牌，防止死循环）
        acted_total = 0
        while not self.over and p.alive and acted_total < 40:
            acted = self.ask_use_phase_action(p)
            if not acted:
                break
            acted_total += 1
        self.trigger('phaseUseAfter', p)

    def do_discard_phase(self, p):
        self.trigger('phaseDiscardBegin', p)
        # 克己（L1656-1674）：本回合未用/出杀 → 跳过弃牌阶段
        if getattr(p, 'skip_discard', False):
            p.skip_discard = False
            self.trigger('phaseDiscardAfter', p)
            return
        num = p.needsToDiscard()
        if num > 0:
            # 弃到手牌上限
            to_discard = self.choose_to_discard(p, num, area='h')
            for c in to_discard:
                if c in p.hand:
                    p.hand.remove(c)
                    self.discard.append(c)
                    self.lost_hand_card(p)
        self.trigger('phaseDiscardAfter', p)

    def do_jieshu_phase(self, p):
        self.trigger('phaseJieshuBegin', p)
        # 弃掉临时技能（简化：结束阶段清空本回合临时技能）
        p.temp_skills.clear()
        self.trigger('phaseJieshuAfter', p)

    # ================================================================
    # 出牌阶段动作（子类/策略覆盖）
    # ================================================================
    def ask_use_phase_action(self, p):
        """出牌阶段一次动作。返回 True 表示出了一张牌，False 表示过。由策略（ai.py）实现。"""
        raise EngineError('ask_use_phase_action 需由策略实现')

    def choose_to_discard(self, p, num, area='h'):
        raise EngineError('choose_to_discard 需由策略实现')

    # ================================================================
    # 出牌结算链（useCard L19142）
    # ================================================================
    def can_use(self, p, card, targets, as_card=None):
        """只判合法性，不改任何状态（对拍/AI 共用）。

        检查：
        - 牌在手上或为虚拟牌
        - 杀：攻击范围内目标 + 次数限制
        - 桃：自身受伤才可用
        - 顺手牵羊：距离<=1
        - 基础目标合法性（不能打自己/死人）
        """
        eff = as_card if as_card is not None else card
        name = getattr(eff, 'name', None)
        # 牌必须可被使用（在手上）
        if as_card is None and card not in p.hand:
            return False, '牌不在手牌'
        if not p.alive:
            return False, '使用者已死'
        # 杀：次数 + 距离 + 目标
        if name == 'sha':
            if self.phase == 'phaseUse' and self.sha_used_this_turn(p) >= self.sha_use_limit(p):
                return False, '杀次数已用尽'
            bad = [t for t in targets if not t.alive or t is p or not p.inRange(t)]
            if bad:
                return False, '杀目标非法或不在攻击范围'
        elif name == 'tao':
            if p.hp >= p.maxHp:
                return False, '满血不能吃桃'
            if any(t is not p for t in targets):
                return False, '桃只能对自己'
        elif name == 'shunshou':
            bad = [t for t in targets if not t.alive or t is p or p.distanceTo(t, 'global') > 1
               or t.countCards('hejsx') == 0]  # 无名杀：目标须有可拿牌（手/装/判定任一）
            if bad:
                return False, '顺手目标非法或距离>1'
        elif name == 'wuzhong':
            if targets and any(t is not p for t in targets):
                return False, '无中生有只能对自己'
        elif name == 'guohe':
            bad = [t for t in targets if not t.alive or t is p or t.countCards('hejsx') == 0]
            if bad:
                return False, '过河目标非法或无可拆'
        elif name == 'huogong':
            bad = [t for t in targets if not t.alive or t is p or t.countCards('h') == 0]
            if bad:
                return False, '火攻目标非法或目标无手牌（需展示手牌）'
        elif name == 'juedou':
            bad = [t for t in targets if not t.alive or t is p or t.countCards('h') == 0]
            if bad:
                return False, '决斗目标非法或目标无手牌'
        elif name == 'lebu':
            bad = [t for t in targets if not t.alive or t is p
                   or any(getattr(x, 'name', '') == 'lebu' for x in t.judge_area)]
            if bad:
                return False, '乐不思蜀目标非法或判定区已有乐'
        elif name == 'bingliang':
            bad = [t for t in targets if not t.alive or t is p
                   or any(getattr(x, 'name', '') == 'bingliang' for x in t.judge_area)]
            if bad:
                return False, '兵粮寸断目标非法或判定区已有兵粮'
        elif name == 'tiesuo':
            bad = [t for t in targets if not t.alive or t is p
                   or bool(getattr(t, 'chained', False))]
            if bad:
                return False, '铁索连环目标非法或已横置'
        elif name == 'jiedao':
            # 无名杀：目标装备区必须有武器（借刀杀人只能对「装备区有武器」的角色）
            bad = [t for t in targets if not t.alive or t is p
                   or not any(getattr(x, 'cardtype', '') == 'equip'
                              and getattr(x, 'subtype', '') == 'equip1'
                              for x in t.equips.values())]
            if bad:
                return False, '借刀杀人目标非法或目标无武器'
        # 通用：目标不能是死人
        if any(not t.alive for t in targets):
            return False, '目标已死'
        return True, 'ok'

    def use_card(self, p, card, targets, as_card=None, virtual_from=None):
        """使用一张牌。as_card: 转化牌（技能 viewAs，虚拟牌）；virtual_from:
        转化消耗的实体牌（由调用方/技能事先移除，这里补入弃牌堆）。返回是否成功结算。"""
        eff_card = as_card if as_card is not None else card
        # 杀使用次数限制（usable:1；咆哮/江陵多刀无限；跋扈+1 仅在非兵临模式）
        if getattr(eff_card, 'name', None) == 'sha' and self.phase == 'phaseUse':
            if self.sha_used_this_turn(p) >= self.sha_use_limit(p):
                return False
        if virtual_from is not None:
            for c in virtual_from:
                if c in p.hand:
                    p.hand.remove(c)
                self.discard.append(c)
        else:
            if card in p.hand:
                p.hand.remove(card)
                self.discard.append(card)
        p.recordUseCard(eff_card)
        self.lost_hand_card(p)
        # 最近一次出牌（采集用）
        self.last_use = {'p': p, 'c': self._fmt_card(eff_card), 't': [t.name for t in targets]}

        ev = {'card': eff_card, 'player': p, 'targets': list(targets),
              'baseDamage': 1, 'cancelled': False}
        # 初始化 per-target 钩子数据（无双/铁骑等会写入）
        ev['shanRequired'] = {}
        ev['direct_hit_targets'] = []
        self.trigger('useCard1', ev)
        if ev['cancelled']:
            return False
        self.trigger('useCard2', ev)
        self.trigger('useCard', ev)
        if ev['cancelled']:
            return False

        # 无懈（锦囊）
        if self.trigger_wuxie(ev):
            return False

        # per-target 触发（useCardToPlayered：马超铁骑/吕布无双在此挂）
        for t in list(ev['targets']):
            if t.alive:
                self.trigger('useCardToPlayered', {'player': p, 'card': ev['card'],
                                                   'target': t, 'ev': ev})

        eff = CardEffect(self, ev)
        eff.run()
        return True

    def sha_use_limit(self, p):
        """本回合可使用的杀次数。"""
        if 'paoxiao' in p.skills or p.turn_flags.get('no_sha_limit'):
            return 10 ** 9
        base = 1
        if p.identity == 'zhu' and 'bahu' in p.skills:
            base += 1  # 跋扈：杀次数+1（兵临模式无跋扈，这里仅为兜底）
        return base

    def sha_used_this_turn(self, p):
        cur = p.history[-1] if p.history else {}
        return sum(1 for c in cur.get('useCard', []) if getattr(c, 'name', None) == 'sha')

    def make_virtual_card(self, name, src_card):
        """由一张实体牌构造虚拟牌（viewAs 单张转化：保留原花色/点数）。"""
        from .cards import Card
        return Card(name, src_card.suit, src_card.number, cid=-1)

    @staticmethod
    def _fmt_card(c):
        sl = {'spade': 's', 'club': 'c', 'heart': 'h', 'diamond': 'd'}.get(c.suit, 'n')
        return f'{c.name}{c.number}{sl}'

    def record(self, kind, player, event, result=None):
        """决策点上报（selfplay 产数据用）。recorder 为空时零开销。"""
        if self.recorder is not None:
            self.recorder(self, player, kind, event, result or {})

    def trigger_wuxie(self, ev):
        """锦囊无懈响应链（_wuxie）：所有存活角色依次可打无懈。返回 True=被无懈。"""
        if ev['card'].cardtype not in ('trick', 'delay'):
            return False
        # 简化：询问每个有手牌的角色是否打无懈（由策略 AI 决定）
        chain_active = True
        for p in self.alive_players():
            if self.ask_wuxie(p, ev):
                chain_active = not chain_active  # 交替
                if not chain_active:
                    break
        # 若最后状态为"被中和" → 取消
        return chain_active is False

    def ask_wuxie(self, p, ev):
        raise EngineError('ask_wuxie 需由策略实现')

    # ================================================================
    # 伤害/濒死/死亡（damage L20755 / dying L21020 / die L21064）
    # ================================================================
    def damage(self, target, num=1, source=None, nature=None, card=None):
        ev = {'player': target, 'num': num, 'source': source, 'nature': nature, 'card': card,
              'cancelled': False}
        self.trigger('damageBegin1', ev)
        self.trigger('damageBegin2', ev)
        self.trigger('damageBegin3', ev)
        if ev['cancelled']:
            return
        target.stat['damaged'] += ev['num']
        if source and source != target:
            source.stat['damage'] += ev['num']
        target.hp -= ev['num']
        if target.hp < 0:
            target.hp = 0
        target.update()
        self.trigger('damageEnd', ev)
        # 铁索传导：属性伤害按横置链传导
        if ev.get('nature') and target.linked:
            chain = [p for p in self.players if p is not target and p.linked and p.alive]
            for q in chain:
                if self.over or not q.alive:
                    break
                q.linked = False
                self.damage(q, ev['num'], source=source, nature=ev.get('nature'), card=ev.get('card'))
            target.linked = False
        # 濒死
        if target.hp <= 0 and target.alive:
            self.handle_dying(target, source)

    def lose_hp(self, target, num=1, source=None):
        """失去体力（L20934-20952）：同样可进濒死。"""
        target.hp -= num
        if target.hp < 0:
            target.hp = 0
        target.update()
        if target.hp <= 0 and target.alive:
            self.handle_dying(target, source)

    def recover(self, target, num=1):
        target.hp = min(target.maxHp, target.hp + num)
        target.update()

    def handle_dying(self, p, source):
        """濒死：_save（L34617-34691）。求救顺序 当前回合角色→伤害来源→其余按座次；
        濒死者自己也参与（可用自己的桃/急救）。"""
        if not p.alive:
            return
        self.trigger('dying', {'player': p, 'source': source})
        if self.over or not p.alive:
            return
        order = []
        for cand in [self.current, source] + list(self.players):
            if cand and cand.alive and cand not in order:
                order.append(cand)
        for savior in order:
            if self.over:
                return
            if not p.alive or p.hp > 0:
                return
            saved = self.ask_save(savior, p)
            if saved:
                # game.js：救后若仍濒死，继续向后求救（直到桃用尽或救活）
                continue
        if p.alive and p.hp <= 0:
            self.die(p, source)

    def ask_save(self, savior, dying):
        raise EngineError('ask_save 需由策略实现')

    def die(self, p, source):
        if not p.alive:
            return
        p.alive = False
        if source and source != p:
            source.stat['kill'] += 1
        # 弃置所有牌（hejsx L21185-21189）
        for c in list(p.hand) + list(p.equips.values()) + list(p.judge_area):
            self.discard.append(c)
        p.hand = []
        p.equips = {}
        p.judge_area = []
        self.trigger('die', {'player': p, 'source': source})
        # 模式钩子：斗地主身份奖惩/胜负（mode 里实现）
        self.on_die(p, source)
        self.check_result()

    def on_die(self, p, source):
        """子类/模式覆盖（斗地主：农民死亡另一农民 chooseDrawRecover(2)；胜负判定）。"""
        raise EngineError('on_die 需由模式实现')

    def check_result(self):
        raise EngineError('check_result 需由模式实现')

    # ================================================================
    # 失去牌钩子（连营/枭姬）
    # ================================================================
    def lost_hand_card(self, p):
        """手牌减少一次后调用：陆逊连营（L1871-1900）失去最后手牌摸1。"""
        if not p.alive or 'lianying' not in p.skills:
            return
        if p.countCards('h') == 0:
            p.hand.extend(self.draw_top(1))

    def lost_equip_card(self, p, equip):
        """装备区失去一张装备后调用：孙尚香枭姬（L1901-1938）摸2。"""
        if not p.alive or 'xiaoji' not in p.skills:
            return
        p.hand.extend(self.draw_top(2))

    # ================================================================
    # 判定（judge L21340）
    # ================================================================
    def judge(self, p, judge_fn=None):
        """翻牌堆顶一张，计算判定结果。judge_fn(card)->>0/0/<0。"""
        cards = self.draw_top(1)
        if not cards:
            return {'bool': None, 'card': None, 'judge': 0, 'color': None, 'suit': None, 'number': None}
        card = cards[0]
        # 判定牌置入弃牌堆
        self.discard.append(card)
        result = {
            'card': card,
            'name': card.name,
            'number': card.number,
            'suit': card.suit,
            'color': card.color,
        }
        fn = judge_fn or (lambda c: 0)
        score = fn(card)
        result['judge'] = score
        result['bool'] = True if score > 0 else (False if score < 0 else None)
        self.trigger('judge', {'player': p, 'result': result})
        return result

    def judge_delay(self, card, p):
        """判定区延时锦囊结算。lebu: 红桃成功; shandian: 黑桃2-9失败受3雷伤; binglinchengxia: 非方块受1伤或弃装备。"""
        from . import effects
        effects.run_delay(self, card, p)

    # ================================================================
    # 技能触发（skills.py 注册；简化：遍历所有玩家技能按 trigger 匹配）
    # ================================================================
    def trigger(self, name, event):
        """触发所有监听 name 的技能。event 为 dict 或 Player（转成 player 字段）。"""
        if event is None:
            ev = {}
        elif isinstance(event, Player):
            ev = {'player': event}
        else:
            ev = event
        # 按座位顺序遍历所有存活玩家技能
        from . import skills
        for p in list(self.players):
            if not p.alive:
                continue
            skills.invoke(self, p, name, ev)
        return ev


# ------------------------------------------------------------------
# 牌效果执行器（简化：把牌 content 分发给 effects.py）
# ------------------------------------------------------------------
class CardEffect:
    def __init__(self, game, ev):
        self.game = game
        self.ev = ev

    def run(self):
        from . import effects
        effects.run_card(self.game, self.ev)


def keep_seat_order(players):
    return sorted(players, key=lambda p: p.seat)