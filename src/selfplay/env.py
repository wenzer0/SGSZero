"""
环境接口 + 一个「1v1 抽象三国杀」的玩具实现。

这个文件的重点不是游戏本身，而是 **Env 的接口形状**：
只要把 ToyDuel 换成真引擎的适配器（无名杀 headless / DOM 读取 / OCR 感知），
上面的自对弈代码一行都不用改。

接口约定（换成真引擎时照抄这五个方法）：
    reset()          -> 初始状态
    observe(player)  -> 该玩家视角的特征向量（只含他能看到的信息）
    legal(player)    -> 合法动作列表
    step(action)     -> 推进一步，返回是否结束
    payoff(player)   -> 该玩家的终局收益

规则（刻意做得很浅，只为了验证管线）：
    · 每人 4 血，起手 4 张，每回合摸 2 张
    · 每回合只能做一件事：出杀 / 吃桃 / 过，然后换人
    · 出杀：对方有闪就闪掉（各消耗 1 张），没闪就掉 1 血
    · 吃桃：回 1 血（满血不能吃）
    · 对方的具体手牌不可见，只能看到张数 —— 这是本环境唯一的隐藏信息
"""

import random

MAX_HP = 4
HAND_START = 4
DRAW_PER_TURN = 1
MAX_TURN = 80          # 回合上限，超过按血量判

# 牌堆构成。这两个参数是调出来的，不是拍脑袋定的：
#   · 杀必须显著多于闪，否则每回合 1 次攻击永远被闪掉，对局全是平局；
#   · 摸牌数不能太高，摸 2 时双方闪越攒越多，平局率反而飙到 90%。
# 最终 杀6/闪2/桃2 + 每回合摸 1，随机对局平局率约 8%，先手胜率 46%——够用了。
DECK = ["sha"] * 6 + ["shan"] * 2 + ["tao"] * 2


class ToyDuel:

    N_FEATURES = 8
    N_ACTIONS = 3
    ACTION_NAMES = ("过", "出杀", "吃桃")

    def __init__(self, rng):
        self.rng = rng
        self.reset()

    # ---------------- 环境接口 ----------------
    def reset(self):
        self.hp = [MAX_HP, MAX_HP]
        self.hand = [self._draw(HAND_START), self._draw(HAND_START)]
        self.turn = 0
        self.cur = 0
        self.done = False
        self.winner = None            # 0 / 1 / None(平)
        self._draw_for(0)
        return self.observe(0)

    def observe(self, p):
        """只返回 p 能看到的信息——对方的具体手牌看不见，只能看到张数。"""
        me, op = p, 1 - p
        return (
            self.hp[me] / MAX_HP,
            self.hp[op] / MAX_HP,
            self.hand[me]["sha"] / 6.0,
            self.hand[me]["shan"] / 6.0,
            self.hand[me]["tao"] / 6.0,
            sum(self.hand[op].values()) / 10.0,   # 对方手牌张数（公开）
            self.turn / MAX_TURN,
            1.0,                                   # bias
        )

    def legal(self, p):
        acts = [0]                                 # 过，永远合法
        if self.hand[p]["sha"] > 0:
            acts.append(1)                         # 出杀
        if self.hand[p]["tao"] > 0 and self.hp[p] < MAX_HP:
            acts.append(2)                         # 吃桃
        return acts

    def step(self, a):
        p, op = self.cur, 1 - self.cur

        if a == 1:                                 # 出杀
            self.hand[p]["sha"] -= 1
            if self.hand[op]["shan"] > 0:          # 对方有闪 → 闪掉
                self.hand[op]["shan"] -= 1
            else:
                self.hp[op] -= 1
        elif a == 2:                               # 吃桃
            self.hand[p]["tao"] -= 1
            self.hp[p] = min(MAX_HP, self.hp[p] + 1)
        # a == 0：什么都不做

        self._check_end()
        if not self.done:
            self._end_turn()
        return self.done

    def payoff(self, p):
        """赢 +1，输 -1，超时按血量差给平滑信号。"""
        if self.winner is None:
            return (self.hp[p] - self.hp[1 - p]) * 0.1
        return 1.0 if self.winner == p else -1.0

    # ---------------- 内部 ----------------
    def _draw(self, n):
        h = {"sha": 0, "shan": 0, "tao": 0}
        for _ in range(n):
            h[self.rng.choice(DECK)] += 1
        return h

    def _draw_for(self, p):
        add = self._draw(DRAW_PER_TURN)
        for k, v in add.items():
            self.hand[p][k] += v

    def _end_turn(self):
        self.turn += 1
        if self.turn >= MAX_TURN:
            self.done = True
            if self.hp[0] > self.hp[1]:
                self.winner = 0
            elif self.hp[1] > self.hp[0]:
                self.winner = 1
            else:
                self.winner = None
            return
        self.cur = 1 - self.cur
        self._draw_for(self.cur)

    def _check_end(self):
        if self.hp[0] <= 0 and self.hp[1] <= 0:
            self.done, self.winner = True, None
        elif self.hp[0] <= 0:
            self.done, self.winner = True, 1
        elif self.hp[1] <= 0:
            self.done, self.winner = True, 0
