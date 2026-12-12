# -*- coding: utf-8 -*-
"""
engine/p138_search_boost.py —— 一步搜索增强的小样本验证（有界）

依据：P137 修正诊断显示「最优动作比规则 AI 实际动作多赢 5~7pt」，验证把搜索接进决策能否真的提升胜率。

底座与口径冻结：公平底座（4 人 1主+2忠+1反、主公 6 血）、seed 900000..900199（200 局）、
                按身份分层、detail 含 players、R 臂同口径重测。

三臂，只换 seat0 的**反贼位**决策逻辑：
  R      ：规则 AI（基线）
  S-lite ：规则 AI + 一步搜索 —— 每个出牌决策点，对合法动作各做 **20 次 rollout**（对手规则 AI），
           选胜率最高的动作；rollout 用 deepcopy 真状态、跑到局终、胜负 ±1
  S-ctrl ：**sham 对照** —— 同样 20 次 rollout 的计算量，但**随机选动作**（证明提升来自搜索而非额外计算/随机流）

判据（写死）：
  达标：S-lite fan 位配对显著 > R（CI 下界 >0）且 > S-ctrl → 搜索带来真实提升
  S-lite ≈ R 或与 sham 无差 → 一步搜索未转化为胜率

用法：
  .venv/Scripts/python.exe engine/p138_search_boost.py --games 200 --rollouts 20
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import legal_cards
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS, wilson, paired_wald


class SearchPolicy(RuleAI):
    """seat0 且 fan 位用搜索/随机；其余走规则 AI。"""

    def __init__(self, rng=None, mode='R', rollouts=20, target_seat=0, stats=None):
        super().__init__(rng=rng)
        self.mode = mode            # 'R' | 'lite' | 'ctrl'
        self.rollouts = rollouts
        self.target_seat = target_seat
        self.stats = stats if stats is not None else {'decisions': 0, 't': 0.0, 'rollouts': 0}
        self._rng_seed = rng.randrange(1 << 30) if rng else 12345

    def _rollout_wr(self, game, seat, card):
        won = 0
        for r in range(self.rollouts):
            try:
                gg = copy.deepcopy(game)
                pp = [q for q in gg.players if q.seat == seat][0]
                c2 = None
                for cc in pp.hand:
                    if (cc.name, cc.number, cc.suit) == (card.name, card.number, card.suit):
                        c2 = cc
                        break
                if c2 is None:
                    continue
                gg.use_card(pp, c2, [], as_card=c2)
                gg.strat = RuleAI(rng=random.Random(self._rng_seed * 131 + r))
                gg.phaseLoop(max_rounds=20)
                if not gg.over:
                    gg.check_result()
                if gg.winner == 'fan':
                    won += 1
            except Exception:
                continue
        return won / max(1, self.rollouts)

    def use_phase_action(self, game, p):
        if (self.mode == 'R' or getattr(p, 'seat', -1) != self.target_seat
                or getattr(p, 'identity', None) != 'fan'):
            return super().use_phase_action(game, p)
        cards = legal_cards(game, p)
        if not cards:
            return super().use_phase_action(game, p)
        try:
            return self._search_act(game, p, cards)
        except Exception:
            return super().use_phase_action(game, p)

    def _search_act(self, game, p, cards):
        t0 = time.perf_counter()
        if self.mode == 'lite':
            best_i, best_wr = 0, -1.0
            for i, c in enumerate(cards):
                wr = self._rollout_wr(game, p.seat, c)
                if wr > best_wr:
                    best_wr, best_i = wr, i
            idx = best_i
        else:   # ctrl：同样计算量但随机选
            for c in cards:
                self._rollout_wr(game, p.seat, c)
            idx = self.rng.randrange(len(cards))
        self.stats['decisions'] += 1
        self.stats['t'] += time.perf_counter() - t0
        self.stats['rollouts'] += len(cards) * self.rollouts
        card = cards[idx]
        targets = self._targets_for(game, p, card)
        self._play(game, p, ([card], None), targets)
        return True


def run_arm(mode, seeds, rollouts=20, max_rounds=40):
    stats = {'decisions': 0, 't': 0.0, 'rollouts': 0}
    pol = SearchPolicy(rng=random.Random(2024), mode=mode, rollouts=rollouts, stats=stats)
    rows = []
    for s in seeds:
        idents = shuffled_idents(s)
        g = new_game(s, len(idents), deck_kind='full', idents=idents, zhu_hp_bonus=HP_BONUS)
        g.strat = pol
        try:
            g.phaseLoop(max_rounds=max_rounds)
        except Exception:
            pass
        if not g.over:
            try:
                g.check_result()
            except Exception:
                pass
        me = [q for q in g.players if q.seat == 0][0]
        players = [{'name': q.name, 'identity': q.identity, 'seat': q.seat,
                    'camp': 'zhu' if q.identity in ('zhu', 'zhong') else 'fan',
                    'alive': q.isAlive()} for q in g.players]
        rows.append({'seed': s, 'identity': me.identity, 'winner': g.winner,
                     'won': (g.winner == me.identity) if g.winner is not None else None,
                     'players': players})
    return rows, stats


def summ(rows):
    out = {'games': len(rows), 'detail': rows}
    for key in ('zhu', 'zhong', 'fan'):
        sub = [r for r in rows if r['identity'] == key and r['won'] is not None]
        w = sum(1 for r in sub if r['won'])
        p, lo, hi = wilson(w, len(sub))
        out[key] = {'n': len(sub), 'won': w, 'winRate': p, 'ci': [lo, hi]}
    allv = [r for r in rows if r['won'] is not None]
    w = sum(1 for r in allv if r['won'])
    p, lo, hi = wilson(w, len(allv))
    out['all'] = {'n': len(allv), 'won': w, 'winRate': p, 'ci': [lo, hi]}
    return out


def pair(A, B, layers=('all', 'fan', 'zhu', 'zhong')):
    a = {r['seed']: r for r in A['detail']}
    b = {r['seed']: r for r in B['detail']}
    res = {}
    for layer in layers:
        bb = cc = n = 0
        for s in a:
            if s not in b:
                continue
            ra, rb = a[s], b[s]
            if layer != 'all' and ra['identity'] != layer:
                continue
            if ra['won'] is None or rb['won'] is None:
                continue
            n += 1
            if ra['won'] and not rb['won']:
                bb += 1
            elif rb['won'] and not ra['won']:
                cc += 1
        d, ci, p = paired_wald(bb, cc, n)
        res[layer] = {'n': n, 'aOnly': bb, 'bOnly': cc, 'diff': d, 'ci': ci, 'p': p}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--rollouts', type=int, default=20)
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    arms = {}
    stats = {}
    for mode in ('R', 'lite', 'ctrl'):
        t0 = time.time()
        rows, st = run_arm(mode, seeds, args.rollouts, args.max_rounds)
        S = summ(rows)
        arms[mode] = S
        stats[mode] = {'decisions': st['decisions'], 'sec': round(time.time() - t0, 1),
                       'rollouts': st['rollouts'],
                       'msPerDecision': round(st['t'] / max(1, st['decisions']) * 1000, 1)}
        print(f"[{mode}] all {S['all']['won']}/{S['all']['n']}={S['all']['winRate']:.3f} "
              f"zhu {S['zhu']['won']}/{S['zhu']['n']} zhong {S['zhong']['won']}/{S['zhong']['n']} "
              f"fan {S['fan']['won']}/{S['fan']['n']}={S['fan']['winRate']:.3f} "
              f"| 决策点 {stats[mode]['decisions']} 耗时 {stats[mode]['sec']}s "
              f"({stats[mode]['msPerDecision']}ms/决策)", flush=True)

    P = {'lite_vs_R': pair(arms['lite'], arms['R']),
         'lite_vs_ctrl': pair(arms['lite'], arms['ctrl']),
         'ctrl_vs_R': pair(arms['ctrl'], arms['R'])}
    for name, pv in P.items():
        for layer in ('all', 'fan'):
            v = pv[layer]
            print(f"  {name}[{layer}]: n={v['n']} A独={v['aOnly']} B独={v['bOnly']} "
                  f"diff={v['diff']*100:+.1f}pt CI {v['ci'][0]*100:+.1f}..{v['ci'][1]*100:+.1f} p={v['p']:.4f}")

    lite_fan = P['lite_vs_R']['fan']
    lite_ctrl_fan = P['lite_vs_ctrl']['fan']
    win_vs_R = lite_fan['ci'][0] > 0
    win_vs_ctrl = lite_ctrl_fan['diff'] > 0
    if win_vs_R and win_vs_ctrl:
        verdict = '搜索能带来真实提升（S-lite fan 位显著 > R 且 > S-ctrl）'
    else:
        verdict = '一步搜索未转化为胜率（S-lite ≈ R 或与 sham 无差）'
    print(f'\n判定：{verdict}')

    out = {'config': {'games': args.games, 'rolloutsPerAction': args.rollouts,
                      'seedStart': args.seed_start, 'carrier': 'fullrule_gym 公平底座（P134）',
                      'arms': {'R': '纯规则 AI', 'lite': '规则 AI + 一步搜索（20 rollout/动作）',
                               'ctrl': 'sham 对照（同计算量，随机选动作）'},
                      'note': '只验证搜索增强，不改 RL 网络、不换底座'},
           'arms': {k: {kk: v[kk] for kk in ('all', 'zhu', 'zhong', 'fan')} for k, v in arms.items()},
           'stats': stats, 'pairs': P, 'verdict': verdict}
    with open(os.path.join(args.out, 'p138_search_boost.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p138_search_boost.json')


if __name__ == '__main__':
    main()
