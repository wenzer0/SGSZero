# -*- coding: utf-8 -*-
"""
engine/ai.py — 规则 AI 策略层（老师）

对接点：DoudizhuGame.ask_use_phase_action / respond / save / wuxie / discard / choose_* 。

v2 变更（对齐规则事实表 v2 + 兵临源码实测）：
- 杀使用次数限制（每回合限1，咆哮/江陵多刀除外）
- 农民优先集火地主、有桃救队友（不救地主）；地主攻击低血农民
- viewAs 类技能（武圣/倾国/奇袭/国色/龙胆/急救）在出牌/响应/濒死中可用
- 主动技能（制衡/苦肉/青囊/结姻/离间/反间/仁德/急节/樊城）在出牌阶段按优先级尝试
- 锦囊目标按真实规则：南蛮/万箭/桃园/五谷面向所有其他角色
- 每步决策通过 game.record() 上报（selfplay 产数据用），无 recorder 时零开销
"""

import random
from . import attitude as _att
from . import ai_rules as _rules  # 敌我好感


class RuleAI:
    """规则 AI：优先集火、保命、配合队友。"""

    def __init__(self, rng=None, aggression=0.7):
        self.rng = rng or random.Random()
        self.aggression = aggression

    # hmm——先定义牌价值（弃牌/制衡用）
    def _card_value(self, c):
        if c.name in ('shan', 'tao'):
            return 3
        if c.name == 'sha':
            return 2
        if c.name == 'wuxie':
            return 3
        if c.name in ('wuzhong', 'juedou', 'nanman', 'wanjian', 'guohe', 'shunshou'):
            return 2
        if c.name == 'taoyuan':
            return 2
        return 1

    def _is_junk(self, c):
        return self._card_value(c) < 2

    # skills that let a general survive on cards (huatuo jijiu/qingnang, etc.)
    SELF_HEALER_SKILLS = {'jijiu', 'qingnang'}

    def _is_self_healer(self, q):
        if not q:
            return False
        return bool(set(q.skills) & self.SELF_HEALER_SKILLS)

    # ==================================================================
    # 出牌阶段
    # ==================================================================
    def _play_high_value_tricks(self, game, p):
        """get.order 驱动：order>=5 的锦囊优先打（无中>顺>拆>AOE>决斗>铁索>火攻）。"""
        from . import skills as S
        order = _rules.CARD_ORDER
        # 候选：手里按 order 降序
        tricks = [c for c in p.hand if c.name in order and c.cardtype == 'trick']
        tricks.sort(key=lambda c: -order.get(c.name, 0))
        for c in tricks:
            nm = c.name
            if nm == 'wuzhong':
                self._use_phased(game, p, c, [p], as_card=c)
                return True
            if nm in ('guohe', 'shunshou'):
                # 有目标可拆/可取才用
                t = self._best_target_cards(game, p)
                if t and t.countCards('hejsx') > 0:
                    if nm == 'shunshou' and p.distanceTo(t, 'global') > 1:
                        continue
                    self._use_phased(game, p, c, [t], as_card=c)
                    return True
                continue
            if nm in ('nanman', 'wanjian'):
                ts = self._trick_targets(game, p, nm)
                # AOE：只在自己不受重创时开（简化：自己 hp<=1 且没闪要慎开南蛮/万箭）
                if nm == 'nanman' and p.hp <= 1 and not any(x.name == 'sha' for x in p.hand):
                    continue
                if ts:
                    self._use_phased(game, p, c, ts, as_card=c)
                    return True
                continue
            if nm == 'juedou':
                ts = self._trick_targets(game, p, 'juedou')
                my_sha = sum(1 for x in p.hand if x.name == 'sha')
                if ts and (my_sha >= 1 or ts[0].countCards('h') <= 1):
                    self._use_phased(game, p, c, ts[:1], as_card=c)
                    return True
                continue
            if nm == 'tiesuo':
                # 铁索：横置1-2个敌方（简化：选未横置的敌）
                unlinked = [q for q in self._enemies(game, p) if not q.linked]
                if unlinked:
                    self._use_phased(game, p, c, unlinked[:2], as_card=c)
                    return True
                continue
            if nm == 'huogong':
                # 火攻：目标有手牌才用（需要同花色弃牌）
                for t in self._enemies(game, p):
                    if t.countCards('h') > 0 and any(x.suit == t.hand[0].suit for x in p.hand):
                        self._use_phased(game, p, c, [t], as_card=c)
                        return True
                continue
        return False

    def _use_phased(self, game, p, card, targets, as_card=None):
        """use_card + 补记 phaseUse 出牌决策（修复少记）。"""
        # 接受 as_card=但不用（自给 card）：片面替换后的残留，追踪用
        game.use_card(p, card, targets, as_card=card)
        if game.recorder is not None:
            cs = [self._card_str(card)]
            ts = [t.name for t in targets if t.alive]
            game.record('chooseToUse', p, 'phaseUse',
                     {'cards': cs, 'targets': ts, 'bool': True})
    def use_phase_action(self, game, p):
        """返回 True=出了一张牌/发动了技能，False=过。"""
        from . import skills as S

        # --- 0) 主动技能（低消耗高价值，先试） ---
        for sid in ('zhuSkill_fancheng', 'kurou', 'zhiheng', 'qingnang', 'jieyin',
                    'lijian', 'fanjian', 'rende', 'xinfu_jijie'):
            if sid in p.skills and S.try_activate(game, p, sid):
                return True

        # --- 1) 装备 ---
        for c in list(p.hand):
            if c.cardtype == 'equip':
                old = p.equips.get(c.subtype)
                if old and old.name == c.name:
                    continue
                self._use_phased(game, p, c, [], as_card=c)
                return True

        # --- 2) 桃：受伤才吃 ---
        if p.hp < p.maxHp:
            for c in list(p.hand):
                if c.name == 'tao':
                    self._use_phased(game, p, c, [p], as_card=c)
                    return True

        # --- 2.5) 高价值锦囊优先（get.order 驱动：无中/顺/拆/AOE 先于杀） ---
        if self._play_high_value_tricks(game, p):
            return True

        # --- 3) 杀：有目标就打（含武圣/龙胆转化） ---
        targets = self._sha_targets(game, p)
        if targets:
            used_sha = game.sha_used_this_turn(p)
            limit = game.sha_use_limit(p)
            if used_sha < limit:
                sha_card = self._find_card_or_view(game, p, 'sha', for_use=True)
                if sha_card is not None:
                    t = targets[0]
                    if p.inRange(t):
                        self._play(game, p, sha_card, [t])
                        return True

        # --- 4) 无中生有 ---
        for c in list(p.hand):
            if c.name == 'wuzhong':
                self._use_phased(game, p, c, [p], as_card=c)
                return True

        # --- 5) 过河拆桥 / 顺手牴羊（天然牌或奇袭转化）---
        # self-healer priority: removal goes to healers first
        if self._play_removal(game, p, prefer_healer=True):
            return True

        # --- 6) 决斗 / 南蛮 / 万箭 ---
        for c in list(p.hand):
            if c.name == 'juedou':
                ts = self._trick_targets(game, p, 'juedou')
                # 避免自杀式决斗：自己有杀 或 目标几乎无杀才用
                my_sha = sum(1 for x in p.hand if x.name == 'sha')
                if ts and (my_sha >= 1 or ts[0].countCards('h') <= 1):
                    self._use_phased(game, p, c, ts[:1], as_card=c)
                    return True
            if c.name in ('nanman', 'wanjian'):
                ts = self._trick_targets(game, p, c.name)
                if ts:
                    self._use_phased(game, p, c, ts, as_card=c)
                    return True

        # --- 7) 兵临城下（判定区压制地主/敌人） ---
        for c in list(p.hand):
            if c.name == 'binglinchengxia':
                t = self._pick_enemy(game, p)
                if t and not t.judge_area and t.alive:
                    self._use_phased(game, p, c, [t], as_card=c)
                    return True

        # --- 8) 国色：方片牌当乐（对敌方） ---
        if 'guose' in p.skills:
            vc = S.find_view_as(game, p, 'lebu')
            if vc is not None:
                t = self._pick_enemy(game, p)
                if t and not t.judge_area:
                    self._play(game, p, vc, [t])
                    return True

        # --- 9) 五谷/桃园 ---
        for c in list(p.hand):
            if c.name == 'wugu':
                self._use_phased(game, p, c, game.alive_players(), as_card=c)
                return True
        if p.hp < p.maxHp:
            for c in list(p.hand):
                if c.name == 'taoyuan':
                    # 不帮受伤的敌方回血（地主也是桃园受益者）
                    if any(_att.is_enemy(game, p, q) and q.hp < q.maxHp for q in game.alive_players()):
                        break
                    self._use_phased(game, p, c, game.alive_players(), as_card=c)
                    return True

        # --- 10) 过 ---
        if game.recorder is not None:
            game.record('chooseToUse', p, 'phaseUse', {'pass': True})
        return False

    # ------------------------------------------------------------------
    # 出牌辅助
    # ------------------------------------------------------------------
    def _play(self, game, p, card_combo, targets):
        """打出牌/转化牌。card_combo: (physical_cards, virtual_card)。
        若为虚拟牌，消耗实体牌后以虚拟牌结算。"""
        phys, virt = card_combo
        if virt is None:
            game.use_card(p, phys[0], targets, as_card=phys[0])
        else:
            game.use_card(p, None, targets, as_card=virt, virtual_from=phys)
        # 记录（use_card 内部已 record；此处补决策点记录）
        if game.recorder is not None:
            eff = virt if virt is not None else phys[0]
            cards_str = [self._card_str(eff)]
            src = [self._card_str(c) for c in phys] if virt is not None else []
            res = {'cards': cards_str, 'targets': [t.name for t in targets if t.alive], 'bool': True}
            if src:
                res['src'] = src
            game.record('chooseToUse', p, 'phaseUse', res)

    def _find_card_or_view(self, game, p, as_name, for_use=False):
        """找天然牌或 viewAs 转化。返回 (physical_cards, virtual_card) 或 None。"""
        from . import skills as S
        # 天然牌
        for c in list(p.hand):
            if c.name == as_name:
                return ([c], None)
        # viewAs 转化
        vc = S.find_view_as(game, p, as_name)
        return vc

    def _play_removal(self, game, p, prefer_healer=False):
        """guohe / shunshou (incl. qixi convert). prefer_healer: hit healers first."""
        from . import skills as S
        def target_for():
            if prefer_healer:
                hs = [q for q in self._enemies(game, p)
                      if self._is_self_healer(q) and q.countCards('hejsx') > 0
                      and not S.invalid_target(game, p, q)]
                if hs:
                    return hs[0]
            return self._best_target_cards(game, p)
        for c in list(p.hand):
            if c.name == 'guohe':
                t = target_for()
                if t and t.countCards('hejsx') > 0:
                    self._use_phased(game, p, c, [t], as_card=c)
                    return True
        # 奇袭：黑色牌当过河
        if 'qixi' in p.skills:
            vc = S.find_view_as(game, p, 'guohe')
            if vc is not None:
                t = self._best_target_cards(game, p)
                if t and t.countCards('hejsx') > 0:
                    self._play(game, p, vc, [t])
                    return True
        # 天然顺手（距离≤1）
        for c in list(p.hand):
            if c.name == 'shunshou':
                t = self._best_target_cards(game, p)
                if t and t.countCards('hejsx') > 0 and p.distanceTo(t, 'global') <= 1:
                    self._use_phased(game, p, c, [t], as_card=c)
                    return True
        return False

    def _enemies(self, game, p):
        return _att.best_targets(game, p)  # 敌对目标

    def _teammates(self, game, p):
        return [q for q in game.alive_players() if q.identity == p.identity and q is not p]

    def _pick_enemy(self, game, p):
        es = self._enemies(game, p)
        return es[0] if es else None

    def _best_target_cards(self, game, p):
        """拆/顺目标：AI优化三区打分（敌人牌多/有装备优先）。"""
        from . import skills as S
        es = [q for q in self._enemies(game, p)
              if not S.invalid_target(game, p, q) and q.countCards('hejsx') > 0]
        es.sort(key=lambda q: -_rules.discard_target_score(p, q))
        return es[0] if es else None

    def _sha_targets(self, game, p):
        from . import skills as S
        es = self._enemies(game, p)
        es.sort(key=lambda q: (q.identity != 'zhu', q.hp, q.countCards('h')))
        out = []
        if es:  # synthetic sha card for cannot_damage armor checks
            from .cards import Card as _C
            _sample_sha = _C('sha', 'spade', 5)
        for q in es:
            if not p.inRange(q) or S.invalid_target(game, p, q):
                continue
            # AI optimization: don't waste sha on armor-immune targets
            if _rules.cannot_damage(game, p, q, _sample_sha):
                continue
            out.append(q)
        # target value ordering (low hp / few cards first; farmer hits landlord harder)
        out.sort(key=lambda q: -_rules.sha_target_score(p, q, game))
        # self-healer: prefer burst finish, but never stall by refusing to attack.
        healers = [q for q in out if self._is_self_healer(q)]
        if healers and len(healers) == len(out):
            my_sha = sum(1 for c in p.hand if c.name == 'sha')
            # guohe has no range limit -> always can strip the healer this turn
            has_guohe = any(c.name == 'guohe' for c in p.hand)
            has_qixi = 'qixi' in p.skills and any(c.color == 'black' for c in p.hand)
            burst = my_sha >= 2 or ('paoxiao' in p.skills) or game.sha_use_limit(p) > 1
            if burst:
                return out                     # burst -> smash the healer
            if has_guohe or has_qixi:
                return []                       # strip first (removal step runs)
            return out                          # no strip capability -> just grind
        return out

    def _trick_targets(self, game, p, name):
        from . import skills as S
        if name in ('nanman', 'wanjian'):
            return [q for q in game.alive_players() if q is not p]
        if name == 'juedou':
            es = [q for q in self._enemies(game, p) if not S.invalid_target(game, p, q)]
            return es
        return []

    # ------------------------------------------------------------------
    # 响应（出杀/出闪，含 viewAs）
    # ------------------------------------------------------------------
    def respond(self, game, p, card_spec, prompt='', evt='respond'):
        need = card_spec.get('name')
        from . import skills as S
        if need == 'shan':
            combo = self._find_card_or_view(game, p, 'shan')
            if combo is not None:
                phys, virt = combo
                if virt is None:
                    p.hand.remove(phys[0])
                    game.discard.append(phys[0])
                    p.recordRespond(phys[0])
                else:
                    S.consume_view(game, p, phys)
                    p.recordRespond(virt)
                game.lost_hand_card(p)
                self._record_respond(game, p, True, evt=evt, cards=[phys[0].name + str(phys[0].number) if phys else None])
                return True
            self._record_respond(game, p, False, evt=evt)
            return False
        if need == 'sha':
            if self.rng.random() < self.aggression:
                combo = self._find_card_or_view(game, p, 'sha')
                if combo is not None:
                    phys, virt = combo
                    if virt is None:
                        p.hand.remove(phys[0])
                        game.discard.append(phys[0])
                        p.recordRespond(phys[0])
                    else:
                        S.consume_view(game, p, phys)
                        p.recordRespond(virt)
                    game.lost_hand_card(p)
                    self._record_respond(game, p, True, evt=evt)
                    return True
            self._record_respond(game, p, False, evt=evt)
            return False
        return False

    def _record_respond(self, game, p, ok, evt='respond', cards=None):
        if game.recorder is not None:
            # 杀→闪 在无名杀记为 chooseToUse(evt=sha)，与其他响应分桶
            kind = 'chooseToUse' if evt == 'sha' else 'chooseToRespond'
            rec = {'bool': ok}
            if cards:
                rec['cards'] = cards
            game.record(kind, p, evt, rec)

    # ------------------------------------------------------------------
    # 濒死：有桃救（只救同阵营 + 自救；急救=华佗回合外红牌当桃）
    # ------------------------------------------------------------------
    def save(self, game, savior, dying):
        from . import skills as S
        if not _att.is_friend(game, savior, dying):
            self._record_save(game, savior, False)
            return False
        # 自身桃
        for c in list(savior.hand):
            if c.name == 'tao':
                savior.hand.remove(c)
                game.discard.append(c)
                game.recover(dying, 1)
                game.lost_hand_card(savior)
                self._record_save(game, savior, True)
                return True
        # 急救：华佗回合外红色牌当桃
        if 'jijiu' in savior.skills and game.current is not savior:
            red = [c for c in savior.hand if c.color == 'red']
            if red:
                c = red[0]
                savior.hand.remove(c)
                game.discard.append(c)
                game.recover(dying, 1)
                game.lost_hand_card(savior)
                self._record_save(game, savior, True)
                return True
        self._record_save(game, savior, False)
        return False

    def _record_save(self, game, savior, ok):
        if game.recorder is not None:
            # 无名杀：_save (溒死求救) 记为 chooseToUse 桶
            game.record('chooseToUse', savior, '_save', {'bool': ok})

    # ------------------------------------------------------------------
    # 无懈：敌方锦囊威胁我方/自己时打
    # ------------------------------------------------------------------
    def wuxie(self, game, p, ev):
        card = ev.get('card')
        if not card:
            return False
        harmful = card.name in ('nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
                                'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
                                'binglinchengxia', 'lebu')
        if not harmful:
            return False
        user = ev.get('player')
        if user and user.identity == p.identity:
            return False  # 队友的锦囊不拆
        targets = ev.get('targets') or []
        relevant = any(t is p or (t and t.identity == p.identity) for t in targets)
        if not relevant:
            return False
        for c in list(p.hand):
            if c.name == 'wuxie':
                p.hand.remove(c)
                game.discard.append(c)
                p.recordRespond(c)
                game.lost_hand_card(p)
                if game.recorder is not None:
                    game.record('chooseToUse', p, '_wuxie', {'bool': True})
                return True
        if game.recorder is not None:
            game.record('chooseToUse', p, '_wuxie', {'bool': False})
        return False

    # ------------------------------------------------------------------
    # 弃牌：低价值先弃
    # ------------------------------------------------------------------
    def choose_discard(self, game, p, num, area='h', prompt=''):
        cards = p.getPosCards(area)
        cards.sort(key=self._card_value)
        pick = cards[:num]
        if game.recorder is not None:
            game.record('chooseToDiscard', p, 'phaseDiscard',
                        {'cards': [self._card_str(c) for c in pick], 'targets': [], 'bool': True})
        return pick

    # ------------------------------------------------------------------
    # 从目标选牌（反馈/过河/顺手）
    # ------------------------------------------------------------------
    def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
        cards = t.getPosCards(area)
        if not cards:
            return None
        def val(c):
            if c.name in ('tao', 'wuxie', 'shan'):
                return 2
            if c.cardtype == 'equip':
                return 3
            return 1
        cards.sort(key=val, reverse=True)
        return cards[0]

    def choose_one_of(self, game, p, cards, prompt=''):
        return cards[0] if cards else None

    def choose_effect_option(self, game, p, skill, options):
        from . import skills as S
        return S.ai_option(game, p, skill, options)

    def use_sha(self, game, holder, target, prompt=''):
        """借刀杀人：持刀者打出【杀】（不计使用次数）。"""
        if holder.inRange(target):
            for c in list(holder.hand):
                if c.name == 'sha':
                    holder.hand.remove(c)
                    game.discard.append(c)
                    holder.recordRespond(c)
                    game.lost_hand_card(holder)
                    game.damage(target, 1, source=holder, card=c)
                    return True
        return False

    def draw_recover(self, game, p):
        """chooseDrawRecover(2)：摸2（默认；受伤严重才回1）。"""
        if p.hp <= p.maxHp - 2:
            p.hand.extend(game.draw_top(2))
        else:
            game.recover(p, 1)

    def choose_steal_targets(self, game, p, num=2):
        """突袭：手牌最多的其他角色（优先敌方）。"""
        others = [q for q in game.alive_players() if q is not p and q.countCards('h') > 0]
        others.sort(key=lambda q: (-q.countCards('h'), 0 if q.identity == 'zhu' else 1))
        return others[:num]

    def legal_targets(self, game, p, card):
        """② 补接口（2026-11-12 用户裁定）：合法目标集合，只做合法性过滤、零打分。
        过滤：死亡/空城(invalid_target) + 距离(inRange) + 防具免疫(cannot_damage)。
        明确不写「该打谁」——出现排序/打分/sha_target_score/hp 降序即触发止损。
        返回 [Player]，3 人局快照下典型大小为 1-2。"""
        from . import skills as _S
        from . import ai_rules as _R
        out = []
        for q in game.alive_players():
            if q is p:
                continue
            if _S.invalid_target(game, p, q):
                continue
            if getattr(card, 'name', '') in ('sha', 'juedou') and not p.inRange(q):
                continue
            if _R.cannot_damage(game, p, q, card):
                continue
            out.append(q)
        return out

    def legal_use(self, game, p, card):
        """① 补接口：该牌当前是否可用（主动牌且未被禁），零打分。"""
        try:
            ok, _ = game.can_use(p, card, [], as_card=card) if hasattr(game, 'can_use') else (True, None)
            return bool(ok)
        except Exception:
            return True

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _card_str(c):
        suit_letter = {'spade': 's', 'club': 'c', 'heart': 'h', 'diamond': 'd'}.get(c.suit, 'n')
        return f'{c.name}{c.number}{suit_letter}'