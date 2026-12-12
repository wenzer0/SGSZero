# -*- coding: utf-8 -*-
"""engine/p137b_lookahead.py —— P137 第三项（一步前瞻信号）最小实现，独立跑避免整脚本卡住"""
import argparse, copy, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import legal_cards
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=20)
    ap.add_argument('--max-rounds', type=int, default=6, dest='max_rounds')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()

    rows = []
    seeds = list(range(900000, 900200))
    for s in seeds:
        if len(rows) >= args.points:
            break
        idents = shuffled_idents(s)
        g = new_game(s, len(idents), deck_kind='full', idents=idents, zhu_hp_bonus=HP_BONUS)
        pol = RuleAI(rng=random.Random(s))
        g.strat = pol
        # 手动发牌（4 张/人）构造未结束的中局决策点，避免 phaseLoop 跑完导致 over
        for q in g.players:
            for _ in range(4):
                if g.pile:
                    q.hand.append(g.pile.pop())
        # 不依赖回合顺序：直接取任一存活、手牌非空的 fan 位玩家作为决策点
        fans = [q for q in g.alive_players() if q.identity == 'fan' and len(q.hand) > 0]
        if not fans:
            continue
        me = fans[0]
        cards = legal_cards(g, me)
        if len(cards) < 2:
            continue
        # 规则 AI 实际会选哪个：用同一 RuleAI 在快照上跑一次 use_phase_action
        snap = copy.deepcopy(g)
        snap.strat = RuleAI(rng=random.Random(s))
        sme = [q for q in snap.players if q.seat == me.seat][0]
        before = set((c.name, c.number, c.suit) for c in sme.hand)
        try:
            snap.strat.use_phase_action(snap, sme)
        except Exception:
            pass
        after = set((c.name, c.number, c.suit) for c in sme.hand)
        used = list(before - after)
        actual = used[0][0] if used else None

        # 每个候选动作 1 次 rollout
        per = []
        for (c0) in cards:
            try:
                gg = copy.deepcopy(g)
                pp = [q for q in gg.players if q.seat == me.seat][0]
                c2 = None
                for cc in pp.hand:
                    if (cc.name, cc.number, cc.suit) == (c0.name, c0.number, c0.suit):
                        c2 = cc
                        break
                if c2 is None:
                    continue
                gg.use_card(pp, c2, [], as_card=c2)
                gg.strat = RuleAI(rng=random.Random(12345))
                gg.phaseLoop(max_rounds=20)
                if not gg.over:
                    gg.check_result()
                per.append({'card': c0.name, 'num': c0.number, 'won': (gg.winner == 'fan')})
            except Exception:
                continue
        if not per:
            continue
        best = max(per, key=lambda x: x['won'])
        # 上界：最优动作的 rollout 胜率（每动作 1 次 → 0/1）；取「有胜算的动作比例」
        upper = sum(1 for x in per if x['won']) / len(per)
        agree = (actual is not None and actual == best['card'])
        rows.append({'seed': s, 'actual': actual, 'best': best['card'],
                     'upper': upper, 'nCands': len(per), 'agree': agree})
        print(f'[{len(rows)}/{args.points}] seed={s} actual={actual} best={best["card"]} '
              f'upper={upper:.2f} n={len(per)} agree={agree}', flush=True)

    n = len(rows)
    agree = sum(1 for r in rows if r['agree'])
    upper = sum(r['upper'] for r in rows) / max(1, n)
    rule_fan = 29 / 46
    print(f'\n===== 一步前瞻 =====')
    print(f'决策点={n} 一致率={agree/max(1,n):.3f} 上界(有胜算动作比例均值)={upper:.3f} 规则 AI fan 实际={rule_fan:.3f}')
    out = {'points': n, 'agreeRate': agree / max(1, n), 'upperBound': upper,
           'ruleFanActual': rule_fan, 'config': {'points': args.points, 'maxRounds': args.max_rounds,
           'rolloutsPerAction': 1, 'note': '每动作 1 次 rollout（未做完整 MCTS）'}, 'detail': rows}
    json.dump(out, open(os.path.join(args.out, 'p137b_lookahead.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('saved p137b_lookahead.json')


if __name__ == '__main__':
    main()
