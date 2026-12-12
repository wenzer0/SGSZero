# -*- coding: utf-8 -*-
"""M3 第 0 步注入修复验证探针 C：修复后不同候选是否产生不同后续状态。

对照（同一决策点、同 rollout seed 结构）：
- 旧 fcf：return forced（live 对象）→ deepcopy 后身份不匹配 → 注入被吞
- 新 fcf：return t.getPosCards(area)[cj]（g2 对象图内牌）→ 身份匹配 → 应生效
判据：新 fcf 下候选间终局分布与候选0（或无注入基线）可区分 → 修复有效，②及
否定链在修复后可重新评估；仍不可区分 → 注入修复未解决或引擎/后续不响应。
少量 rollout 验证，非训练、非主批对局。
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


def rollout(snap, cards, cj, seed_base, mode, n=8):
    """mode='old'（跨对象图 forced）/ 'new'（g2 内按索引取牌）。"""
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

        def fcf_old(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                st.append(forced in t.hand)
                return forced
            return og_cf(game, t, picker, area, prompt, force)

        def fcf_new(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                cnow = t.getPosCards(area)
                pick = cnow[cj] if cj < len(cnow) else None
                st.append(pick in t.hand if pick else False)
                return pick if pick is not None else og_cf(game, t, picker, area, prompt, force)
            return og_cf(game, t, picker, area, prompt, force)

        base2.choose_card_from = fcf_new if mode == 'new' else fcf_old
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
    print(f"决策点: {prompt!r} 候选 {[getattr(c,'name',str(c)) for c in cards[:4]]}")
    nc = min(len(cards), 3)
    for mode in ('old', 'new'):
        print(f"--- mode={mode} ---")
        rows = []
        for cj in range(nc):
            outs = rollout(snap, cards, cj, 100 + cj * 5, mode, n=8)
            hps = [o[0] for o in outs]
            wins = [o[1] for o in outs]
            rds = [o[2] for o in outs]
            mat = {st for o in outs for st in o[3]}
            rows.append((hps, wins, rds, mat))
            print(f"  [候选{cj} {getattr(cards[cj],'name','?')}] hp={hps} win={wins} "
                  f"rounds={rds} 消费匹配={mat}")
        # 候选间是否可区分：hp 序列不同
        distinct = len({tuple(r[0]) for r in rows}) > 1 or len({tuple(r[2]) for r in rows}) > 1
        print(f"  候选间终局分布可区分: {distinct}")


if __name__ == '__main__':
    main()