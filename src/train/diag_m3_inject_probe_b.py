# -*- coding: utf-8 -*-
"""M3 第 0 步注入探针 B：结果层面对比不同候选是否可区分（desat v2 同款注入）。

在探针 A 已证消费端 in_hand=False（身份匹配失败）基础上，本探针把候选0/候选1
各跑 N 次 rollout（seed 同 desat v2 结构），对比终局 hp/回合分布是否可区分。
同时打印每次消费端匹配状态，确认「注入无效 → 候选不可区分」落到结果层面。
判据：候选间终局分布不可区分 → ② 及否定链作废（先修注入）；可区分 → ①②成立。
"""
import copy, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def collect_one():
    found = []
    for games in range(1, 400):
        rng = random.Random(20261111 + games)
        strat = RuleAI(rng=random.Random(101 + games))
        og_orig = strat.choose_card_from

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(found) < 1:
                found.append((copy.deepcopy(game), list(cards), prompt))
            return og_orig(game, t, picker, area, prompt, force)

        strat.choose_card_from = ccf
        g = DoudizhuGame(rng=rng, strat=strat, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=60)
        except Exception:
            pass
        if found:
            return found[0]
    return None


def rollout(snap, cards, cj, seed_base, n=8):
    """desat v2 同款 rollout_point：seed = seed_base + rk*31。"""
    outs = []
    for rk in range(n):
        seed = seed_base + rk * 31
        g2 = copy.deepcopy(snap)
        g2.rng = random.Random(seed)
        base2 = RuleAI(rng=random.Random(9))
        og_cf = base2.choose_card_from
        once = [True]
        forced = cards[cj]
        st = []

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                st.append(forced in t.hand)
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
        outs.append((zh - far, 1 if g2.winner == 'zhu' else 0, g2.roundNumber, st))
    return outs


def main():
    snap, cards, prompt = collect_one()
    if not snap:
        print("未采集到决策点")
        return
    print(f"决策点: {prompt!r} 候选 {[getattr(c,'name',str(c)) for c in cards[:3]]}")
    nc = min(len(cards), 3)
    for cj in range(nc):
        outs = rollout(snap, cards, cj, 100 + cj * 5, n=8)
        hps = [o[0] for o in outs]
        wins = [o[1] for o in outs]
        rds = [o[2] for o in outs]
        inhand = [st for o in outs for st in o[3]]
        print(f"[候选{cj} {getattr(cards[cj],'name','?')}] hp={hps} win={wins} rounds={rds} "
              f"| 消费匹配 {set(inhand)}")
    # 汇总：两个候选的终局 hp 是否完全一致（完全相同=同一动作不可区分）
    a = rollout(snap, cards, 0, 100, n=8)
    b = rollout(snap, cards, 1, 105, n=8)
    same = all((x[0] == y[0] and x[1] == y[1] and x[2] == y[2]) for x, y in zip(a, b))
    print(f"候选0 vs 候选1 终局 (hp,win,rounds) 逐 rollout 完全一致? {same}")


if __name__ == '__main__':
    main()