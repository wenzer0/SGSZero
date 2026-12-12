# -*- coding: utf-8 -*-
"""
engine/mode_doudizhu.py — 兵临城下·斗地主模式

依据 engine/规则事实表_v2.md 第一节（doudizhu.js 全提取）：
- 开局（L5-163）：prepareArena(3)、chooseCharacter、地主加飞扬/跋扈、gameDraw（地主5农民4）
- 叫地主（L419-516）：不叫/一倍/二倍/三倍；一圈后 zhu=tempDizhu||start.previous
- 城池技能（L1965-2101）：襄阳/江陵/樊城（地主）
- 胜负（L282-301）：地主死→农民胜；第3轮起地主活即地主胜
- 农民死亡奖惩（L1915-1924）：另一农民 chooseDrawRecover(2)
- 兵临全局：兵尽（第15轮起loseHp）/歃血（防队友伤限3）/内讧（杀队友阵营败）
- 投石车（L2126-2146）
"""

import random
from .core import Game, PHASE_LIST
from .cards import build_binglin_deck, build_full_deck


class DoudizhuGame(Game):
    """斗地主（两种模式配置）。

    - mode='binglin'（兵临城下）：城池技、兵尽、发牌5/4、无飞扬跋扈（源码filter排除）、无农民死亡奖惩
    - mode='normal'（休闲/正式服）：飞扬/跋扈、发牌4/4、无城池技、无兵尽、农民死亡奖惩「摸2或回1」

    依据 doudizhu.js 源码 + 用户确认的正式服规则。
    """

    # 30将池（实际31，含裴秀；公孙瓒不在运行时池）
    POOL = [
        'guojia', 'xf_yiji', 're_lidian', 'sunquan', 'huanggai', 'daqiao',
        'huatuo', 'zhenji', 'xiahoudun', 'sunshangxiang', 'zhangliao', 'simayi',
        'lvmeng', 'huaxiong', 'diaochan', 'liubei', 'caocao', 're_yuanshu',
        'zhugeliang', 'zhangfei', 'guanyu', 're_xushu', 'luxun', 'xuzhu',
        'machao', 'peixiu', 'zhouyu', 'zhaoyun', 'ganning', 'huangyueying', 'lvbu',
    ]

    # 武将体力（standard.js character 定义）
    HP = {
        'caocao': 4, 'simayi': 3, 'xiahoudun': 4, 'zhangliao': 4, 'xuzhu': 4,
        'guojia': 3, 'zhenji': 3, 'liubei': 4, 'guanyu': 4, 'zhangfei': 4,
        'zhugeliang': 3, 'zhaoyun': 4, 'machao': 4, 'huangyueying': 3,
        'sunquan': 4, 'ganning': 4, 'lvmeng': 4, 'huanggai': 4, 'zhouyu': 3,
        'daqiao': 3, 'luxun': 3, 'sunshangxiang': 3, 'huatuo': 3, 'lvbu': 4,
        'diaochan': 3, 'huaxiong': 6, 're_yuanshu': 4, 're_xushu': 4,
        're_lidian': 3, 'xf_yiji': 3, 'peixiu': 3, 'gongsunzan': 4,
    }
    # 武将性别（标准包 character 定义；离间/结姻用）
    GENDER = {
        'caocao': 'male', 'simayi': 'male', 'xiahoudun': 'male', 'zhangliao': 'male',
        'xuzhu': 'male', 'guojia': 'male', 'zhenji': 'female', 'liubei': 'male',
        'guanyu': 'male', 'zhangfei': 'male', 'zhugeliang': 'male', 'zhaoyun': 'male',
        'machao': 'male', 'huangyueying': 'female', 'sunquan': 'male', 'ganning': 'male',
        'lvmeng': 'male', 'huanggai': 'male', 'zhouyu': 'male', 'daqiao': 'female',
        'luxun': 'male', 'sunshangxiang': 'female', 'huatuo': 'male', 'lvbu': 'male',
        'diaochan': 'female', 'huaxiong': 'male', 're_yuanshu': 'male', 're_xushu': 'male',
        're_lidian': 'male', 'xf_yiji': 'female', 'peixiu': 'male', 'gongsunzan': 'male',
    }
    # 武将技能（standard.js + refresh.js 提取）
    SKILLS_OF = {
        'caocao': ['jianxiong', 'hujia'], 'simayi': ['fankui', 'guicai'],
        'xiahoudun': ['ganglie'], 'zhangliao': ['tuxi'], 'xuzhu': ['luoyi'],
        'guojia': ['tiandu', 'yiji'], 'zhenji': ['luoshen', 'qingguo'],
        'liubei': ['rende', 'jijiang'], 'guanyu': ['wusheng'],
        'zhangfei': ['paoxiao'], 'zhugeliang': ['guanxing', 'kongcheng'],
        'zhaoyun': ['longdan'], 'machao': ['mashu', 'tieji'],
        'huangyueying': ['jizhi', 'qicai'], 'sunquan': ['zhiheng', 'jiuyuan'],
        'ganning': ['qixi'], 'lvmeng': ['keji'], 'huanggai': ['kurou'],
        'zhouyu': ['yingzi', 'fanjian'], 'daqiao': ['guose', 'liuli'],
        'luxun': ['qianxun', 'lianying'], 'sunshangxiang': ['xiaoji', 'jieyin'],
        'huatuo': ['qingnang', 'jijiu'], 'lvbu': ['wushuang1', 'wushuang2'],
        'diaochan': ['lijian', 'biyue'], 'huaxiong': ['yaowu'],
        're_yuanshu': ['rewangzun', 'retongji'], 're_xushu': ['zhuhai', 'qianxin'],
        're_lidian': ['xunxun', 'xinwangxi'], 'xf_yiji': ['xinfu_jijie', 'xinfu_jiyuan'],
        'peixiu': ['xingtu', 'juezhi'],
    }

    def __init__(self, rng=None, strat=None, mode='binglin'):
        # deck by mode: normal(正式服) -> full deck(no replace); binglin -> replaced deck
        deck = build_full_deck() if mode == 'normal' else build_binglin_deck()
        super().__init__(rng=rng or random.Random(), deck=deck)
        self.mode = mode
        self.strat = strat  # 策略（AI/玩家）
        self.bidding_done = False
        if mode == 'binglin':
            self.zhu_skill = 'zhuSkill_' + self.rng.choice(['xiangyang', 'jiangling', 'fancheng'])
        else:
            self.zhu_skill = None  # normal 无城池技
        self.bonusNum = 1
        self.recorder = None  # selfplay 数据记录器（callable(game, player, kind, event, result)）

    # ------------------------------------------------------------------
    # 开局
    # ------------------------------------------------------------------
    def setup(self, zhu_idx=None):
        """3 人局：选将 → 叫地主 → 发牌 → 定位地主技能。"""
        # 随机 3 将
        pool = list(self.POOL)
        self.rng.shuffle(pool)
        picks = pool[:4]  # 每人候选（简化：每人1个，取前3）
        g0, g1, g2 = pool[:3]
        # 叫地主（binglin 流程简化：随机决定）
        bid_order = [0, 1, 2]
        self.rng.shuffle(bid_order)
        zhu_seat = bid_order[0] if zhu_idx is None else zhu_idx
        # 定身份
        seats = []
        for i in range(3):
            identity = 'zhu' if i == zhu_seat else 'fan'
            gen = [g0, g1, g2][i]
            hp = self.HP.get(gen, 3)
            if identity == 'zhu':
                hp = hp + 1  # 两种模式都：叫地主成功 hp++/maxHp++（正式服基础血+1）
            p = self.add_player(gen, i, hp, hp, identity)
            p.gender = self.GENDER.get(gen, 'male')
            for sid in self.SKILLS_OF.get(gen, []):
                p.skills.append(sid)

            if self.mode == 'binglin':
                # 兵临：地主只有城池主公技；全员有兵尽（全局）
                if identity == 'zhu':
                    p.skills.append(self.zhu_skill)
                p.skills.append('binglin_bingjin')
            else:
                # 正式服（休闲）：地主有飞扬+跋扈（doudizhu.js L116-117 addSkill）；无城池技/兵尽
                if identity == 'zhu':
                    p.skills.append('feiyang')
                    p.skills.append('bahu')
            seats.append(p)

        self.zhu = seats[zhu_seat]
        self.zhu.isZhu = True
        self.current = seats[zhu_seat]
        # 发牌：binglin 地主5农民4；正式服/休闲 全员4张（game.js gameDraw 默认 num=4）
        self.rng.shuffle(self.pile)
        for p in seats:
            if self.mode == 'binglin':
                n = 5 if p.identity == 'zhu' else 4
            else:
                n = 4
            for _ in range(n):
                if self.pile:
                    p.hand.append(self.pile.pop())
                else:
                    break
        return seats

    # ------------------------------------------------------------------
    # 出牌阶段动作调度（委托给策略）
    # ------------------------------------------------------------------
    def ask_use_phase_action(self, p):
        if self.strat is None:
            return False  # 无策略则直接过（用于纯逻辑测试）
        return self.strat.use_phase_action(self, p)

    def choose_to_discard(self, p, num, area='h', prompt=''):
        if self.strat is None:
            cards = p.getPosCards(area)[:num]
            return cards
        return self.strat.choose_discard(self, p, num, area, prompt)

    def ask_wuxie(self, p, ev):
        if self.strat is None:
            return False
        return self.strat.wuxie(self, p, ev)

    def ask_save(self, savior, dying):
        if self.strat is None:
            has_tao = any(c.name == 'tao' for c in savior.hand)
            if has_tao:
                for c in savior.hand:
                    if c.name == 'tao':
                        savior.hand.remove(c)
                        self.discard.append(c)
                        self.recover(dying, 1)
                        return True
            return False
        return self.strat.save(self, savior, dying)

    def ask_respond(self, p, card_spec, prompt='', evt='respond'):
        """响应（打出杀/闪）。返回 True 表示成功响应。"""
        if self.strat is None:
            # 默认：有对应牌就出
            for c in p.hand:
                if c.name == card_spec.get('name'):
                    p.hand.remove(c)
                    self.discard.append(c)
                    p.recordRespond(c)
                    return True
            return False
        return self.strat.respond(self, p, card_spec, prompt, evt=evt)

    def choose_card_from(self, t, picker, area='hejsx', prompt='', force=False):
        if self.strat is None:
            cards = t.getPosCards(area)
            return cards[0] if cards else None
        return self.strat.choose_card_from(self, t, picker, area, prompt, force)

    def choose_one_of(self, p, cards, prompt=''):
        if self.strat is None:
            return cards[0] if cards else None
        return self.strat.choose_one_of(self, p, cards, prompt)

    def choose_effect_option(self, p, skill, options):
        if self.strat is None:
            return options[0]
        return self.strat.choose_effect_option(self, p, skill, options)

    def ask_use_sha(self, holder, target, prompt=''):
        """借刀杀人：持刀者对目标打杀。"""
        if self.strat is None:
            for c in holder.hand:
                if c.name == 'sha' and holder.inRange(target):
                    holder.hand.remove(c)
                    self.discard.append(c)
                    holder.recordRespond(c)  # 借刀=打出杀，不计使用次数
                    self.damage(target, 1, source=holder, card=c)
                    return True
            return False
        return self.strat.use_sha(self, holder, target, prompt)

    # ------------------------------------------------------------------
    # 结束/胜负（checkResult L282-301）
    # ------------------------------------------------------------------
    def on_die(self, p, source):
        """死亡钩子。
        - normal(正式服)：农民死亡 → 另一农民 chooseDrawRecover(2)（源码 dieAfter2 仅非 binglin/online 生效）
        - binglin(兵临)：无农民奖惩（dieAfter2 被 filter 排除）；有内讧判负
        """
        if not p.alive and p.identity == 'fan' and self.mode != 'binglin':
            other = None
            for pl in self.players:
                if pl != p and pl.identity == 'fan' and pl.alive:
                    other = pl
                    break
            if other:
                # chooseDrawRecover(2)：摸2或回1
                if self.strat is None:
                    other.hand.extend(self.draw_top(2))
                else:
                    self.strat.draw_recover(self, other)
        # 内讧（binglin_neihong doudizhu.js L1904-1914）：农民杀农民 → 农民阵营判负（地主胜）
        if self.mode == 'binglin' and source and source.alive and source is not p \
                and p.identity == 'fan' and source.identity == 'fan':
            self.over, self.winner = True, 'zhu'
    def check_result(self):
        """胜负（checkResult L282-301）：
        通用：地主死 → 农民胜；地主独活（农民全灭）→ 地主胜。
        binglin 额外：前3轮地主活不结算（源码保护），normal 无此限制。
        与用户确认一致：地主打死2农民→地主胜；2农民打死地主→农民胜。
        """
        if self.over:
            return
        # 胜负只在这两种情况下结算（源码 doudizhu.js L282-301）：
        #   1) 地主死 → 农民胜
        #   2) 场上只剩地主（农民全灭）→ 地主胜
        # 其余情况（地主活且农民还活着）→ 不结算，继续打。
        # 兵临特殊：roundNumber>=3 时地主活即地主胜（L285 例外分支）
        if not self.zhu.alive:
            self.over = True
            self.winner = 'fan'
            return
        if len(self.alive_players()) <= 1:
            # 只剩地主 → 地主胜（任一模式）
            self.over = True
            self.winner = 'zhu'
            return
        if self.mode == 'binglin' and self.roundNumber >= 3:
            # 兵临：第3轮起地主活即地主胜（源码保护分支）
            self.over = True
            self.winner = 'zhu'
    def do_jieshu_phase(self, p):
        self.trigger('phaseJieshuBegin', p)
        # 投石车：手牌数大于你的角色各弃1
        from . import effects
        w = p.getEquip('equip1')
        if w and w.name == 'toushiche':
            effects.toushiche_effect(self, p)
        p.temp_skills.clear()
        self.trigger('phaseJieshuAfter', p)

    def run_full_game(self, max_rounds=200):
        """跑完整局，返回结果 dict。"""
        seats = self.setup()
        # 兵临：gameDraw 后 phaseLoop(game.zhu)（doudizhu.js L161）——地主先行动
        self.phaseLoop(start=self.zhu, max_rounds=max_rounds)
        return {
            'winner': self.winner,
            'stall': getattr(self, 'stall', False),
            'zhu': self.zhu.name,
            'rounds': self.roundNumber,
            'players': [{'name': p.name, 'identity': p.identity, 'hp': p.hp,
                          'alive': p.alive, 'kill': p.stat['kill']} for p in self.players],
            'zhu_skill': self.zhu_skill,
        }

    def choose_steal_targets(self, p, num=2):
        """突袭目标选择：委托策略（AI），无策略时随机。"""
        if self.strat is None:
            others = [q for q in self.alive_players() if q is not p and q.countCards('h') > 0]
            self.rng.shuffle(others)
            return others[:num]
        return self.strat.choose_steal_targets(self, p, num)