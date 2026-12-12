# -*- coding: utf-8 -*-
"""M3 第 0 步注入探针（2026-11-11）：核对 desat 路径不同候选是否真的被注入成不同动作。

背景：desat v2 rollout 里 forced = cards[cj]（采集局对象），g2 = deepcopy(snap) 后
消费端 `cardx in t.hand` 是身份比较（Card 无 __eq__）→ 疑似恒 False → 注入被吞。

本探针：复刻 desat v2 完全相同的采集 + 注入方式，实测：
1) 采集一个 choose_card_from 决策点（顺手/过河/反馈/水淹之一），候选 = 对方牌
2) 按 desat v2 的 rollout_point 方式深拷贝局面、注入 cards[0] vs cards[1]
3) 在消费端打印：forced 是否 `in` g2 目标手牌、target 手牌是否真的被移除、
   注入后胜负/血量是否随候选变化

判据：落到同一动作（消费端匹配失败）→ ② 及否定链作废，先修注入；
确实不同 → ① ② 成立。本探针不对局批量、不训练，属第 0 步允许的核对。
"""
import copy, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def main():
    # 与 desat v2 collect_points 同构：跑规则对弈，抓地主 choose_card_from 决策点
    found = []
    games = 0
    while not found and games < 200:
        games += 1
        sg = 20261111 + games
        rng = random.Random(sg)
        strat = RuleAI(rng=random.Random(101 + games))
        og_orig = strat.choose_card_from

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(found) < 1:
                found.append((copy.deepcopy(game), picker.identity, list(cards), prompt))
            return og_orig(game, t, picker, area, prompt, force)

        strat.choose_card_from = ccf
        g = DoudizhuGame(rng=rng, strat=strat, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=60)
        except Exception:
            pass
    if not found:
        print("未采集到地主 choose_card_from 决策点（200 局内）")
        return
    snap, picker_id, cards, prompt = found[0]
    print(f"采集到决策点: prompt={prompt!r} picker={picker_id} 候选数={len(cards)}")
    print(f"候选牌: {[getattr(c,'name',str(c)) for c in cards]}")
    print(f"候选牌对象 id: {[id(c) for c in cards]}")
    print(f"候选来自 snap? {[c in snap.players[0].hand or any(c in pl.hand for pl in snap.players) for c in cards]}")

    # 复刻 desat v2 rollout_point：deepcopy snap → 注入 forced → 看消费端
    for cj in range(min(len(cards), 2)):
        g2 = copy.deepcopy(snap)
        g2.rng = random.Random(9999 + cj)
        base2 = RuleAI(rng=random.Random(9))
        og_cf = base2.choose_card_from
        once = [True]
        forced = cards[cj]

        # 在消费端观察：注入后 cardx 是否真的被消费（in hand / remove）
        consumed = [None]

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                # 模拟 effects.py 消费逻辑：cardx in t.hand?
                in_hand = forced in t.hand
                consumed[0] = (in_hand, len(t.hand) if in_hand else -1)
                return forced
            return og_cf(game, t, picker, area, prompt, force)

        base2.choose_card_from = fcf
        g2.strat = base2
        g2.recorder = None
        try:
            g2.phaseLoop(start=g2.zhu, max_rounds=60)
        except Exception:
            pass
        zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
        far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
        print(f"[候选{cj}] {getattr(cards[cj],'name',str(cards[cj]))} "
              f"注入后消费: in_hand={consumed[0][0]} | "
              f"终局 hp={zh-far} win={1 if g2.winner=='zhu' else 0} rounds={g2.roundNumber}")


if __name__ == '__main__':
    main()