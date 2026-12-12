# -*- coding: utf-8 -*-
"""
engine/p105_vgreedy.py —— V-贪心策略终局评估（P105 执行令）

正面回答「离线 V 能不能指导选牌」：让 V 贪心策略打完整局，胜负是硬指标。

臂 A = V 贪心：每个出牌决策点 deepcopy 引擎 → 枚举合法动作 → 逐个真实执行 →
        提 after-state 特征 → V 打分 → 选 V 最高动作。
        逐点落盘并列率（top1-top2 < 1e-6 记为并列；特征分辨率不足的证据）。
臂 B = 随机选合法动作（对照，同批 seed）。
同批 seed，N>=120，胜负按身份（zhu/fan）分开记。

用法：
  .venv/Scripts/python.exe engine/p105_vgreedy.py --games 120 --model engine/output/p104_value.pt
"""
import argparse
import copy
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p103_value_diag import feats_for
from engine.p104_advantage import load_value, v_of, legal_actions

TIE_EPS = 1e-6


class EvalPolicy(RuleAI):
    """seat0 用指定动作选择器，其他座位走 RuleAI。arm='greedy'|'random'."""

    def __init__(self, rng=None, arm='greedy', model=None, mu=None, sdv=None,
                 stats=None, target_seat=0):
        super().__init__(rng=rng)
        self.arm = arm
        self.model, self.mu, self.sdv = model, mu, sdv
        self.stats = stats if stats is not None else {'points': 0, 'ties': 0, 'nacts': 0}
        self.target_seat = target_seat

    def _pick(self, game, p):
        acts = legal_actions(game, p)
        if not acts:
            return None
        if self.arm == 'random':
            return acts[self.rng.randrange(len(acts))]
        seat = getattr(p, 'seat', 0)
        vals = []
        for (card, targets) in acts:
            v = None
            try:
                g2 = copy.deepcopy(game)
                p2 = [q for q in g2.players if getattr(q, 'seat', -1) == seat][0]
                c2 = None
                for cc in p2.hand:
                    if cc.name == card.name and cc.number == card.number and cc.suit == card.suit:
                        c2 = cc
                        break
                if c2 is None:
                    continue
                t2 = []
                for tt in targets:
                    for q in g2.players:
                        if getattr(q, 'seat', -1) == getattr(tt, 'seat', -2):
                            t2.append(q)
                            break
                g2.use_card(p2, c2, t2, as_card=c2)
                v = v_of(self.model, self.mu, self.sdv, feats_for(g2, p2))
            except Exception:
                v = None
            vals.append((v, card, targets))
        vals = [x for x in vals if x[0] is not None]
        if not vals:
            return None
        self.stats['points'] += 1
        self.stats['nacts'] += len(vals)
        vs = sorted((v for v, _, _ in vals), reverse=True)
        if len(vs) >= 2 and (vs[0] - vs[1]) < TIE_EPS:
            self.stats['ties'] += 1
        best = max(vals, key=lambda x: x[0])
        return (best[1], best[2])

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) != self.target_seat:
            return super().use_phase_action(game, p)
        got = self._pick(game, p)
        if got is None:
            return super().use_phase_action(game, p)
        card, targets = got
        self._play(game, p, ([card], None), targets)
        return True


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def run_arm(games, arm, model, mu, sdv, seed_start=0, target_seat=0):
    stats = {'points': 0, 'ties': 0, 'nacts': 0}
    detail = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        pol = EvalPolicy(rng=rng, arm=arm, model=model, mu=mu, sdv=sdv,
                         stats=stats, target_seat=target_seat)
        game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        me = [p for p in game.players if getattr(p, 'seat', -1) == target_seat][0]
        ident = getattr(me, 'identity', None)
        won = (winner == ident) if winner is not None else None
        detail.append({'seed': seed, 'identity': ident, 'winner': winner, 'won': won})
    return detail, stats


def summarize(detail, stats, games):
    won = [d for d in detail if d['won'] is True]
    lost = [d for d in detail if d['won'] is False]
    zhu_d = [d for d in detail if d['identity'] == 'zhu']
    fan_d = [d for d in detail if d['identity'] == 'fan']
    w, lo, hi = wilson(len(won), len(detail))
    tie_rate = stats['ties'] / stats['points'] if stats['points'] else 0.0
    avg_acts = stats['nacts'] / stats['points'] if stats['points'] else 0.0
    return {
        'games': len(detail), 'won': len(won), 'lost': len(lost),
        'winRate': w, 'ci': [lo, hi],
        'zhu': {'n': len(zhu_d), 'won': sum(1 for d in zhu_d if d['won'] is True),
                'rate': (sum(1 for d in zhu_d if d['won'] is True) / len(zhu_d)) if zhu_d else None},
        'fan': {'n': len(fan_d), 'won': sum(1 for d in fan_d if d['won'] is True),
                'rate': (sum(1 for d in fan_d if d['won'] is True) / len(fan_d)) if fan_d else None},
        'points': stats['points'], 'tieRate': tie_rate, 'avgActs': avg_acts,
    }


def paired_mcnemar(a, b):
    """A/B 同批 seed 配对：仅 A 胜、仅 B 胜、两臂皆胜、皆负。"""
    A = [d['won'] for d in a]
    B = [d['won'] for d in b]
    onlyA = sum(1 for x, y in zip(A, B) if x is True and y is not True)
    onlyB = sum(1 for x, y in zip(A, B) if y is True and x is not True)
    both = sum(1 for x, y in zip(A, B) if x is True and y is True)
    none = sum(1 for x, y in zip(A, B) if x is not True and y is not True)
    # 精确二项检验（双侧）
    n = onlyA + onlyB
    p = 1.0
    if n > 0:
        from math import comb
        p = sum(comb(n, k) for k in range(0, min(onlyA, onlyB) + 1)) * 2 / (2 ** n)
        p = min(1.0, p)
    return {'onlyA': onlyA, 'onlyB': onlyB, 'both': both, 'none': none, 'p': p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=120)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--model', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'output', 'p104_value.pt'))
    ap.add_argument('--out', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)

    model, mu, sdv = load_value(args.model)
    print(f'[P105] V 模型加载完成：{args.model}', flush=True)

    print(f'[P105] 臂 A = V 贪心：{args.games} 局 (seed {args.seed_start}..)...', flush=True)
    dA, sA = run_arm(args.games, 'greedy', model, mu, sdv, args.seed_start)
    print(f'[P105] 臂 B = 随机合法动作：{args.games} 局...', flush=True)
    dB, sB = run_arm(args.games, 'random', model, mu, sdv, args.seed_start)

    SA = summarize(dA, sA, args.games)
    SB = summarize(dB, sB, args.games)
    mc = paired_mcnemar(dA, dB)

    print('\n===== P105 V-贪心 vs 随机 =====')
    for name, S in (('A(V贪心)', SA), ('B(随机)', SB)):
        print(f"{name}: {S['won']}/{S['games']} 胜率={S['winRate']:.3f} "
              f"CI95={S['ci'][0]:.3f}..{S['ci'][1]:.3f}")
        print(f"   zhu: {S['zhu']['won']}/{S['zhu']['n']} = {S['zhu']['rate']}; "
              f"fan: {S['fan']['won']}/{S['fan']['n']} = {S['fan']['rate']}")
        print(f"   决策点={S['points']} 并列率={S['tieRate']:.3f} 平均候选数={S['avgActs']:.2f}")
    print(f"\n配对四格: 仅A胜={mc['onlyA']} 仅B胜={mc['onlyB']} 皆胜={mc['both']} 皆负={mc['none']} "
          f"p={mc['p']:.4f}")
    diff = SA['winRate'] - SB['winRate']
    print(f"胜率差 A-B = {diff*100:+.1f}pt")

    out = {'A': SA, 'B': SB, 'paired': mc, 'diff': diff,
           'detailA': dA, 'detailB': dB,
           'config': {'games': args.games, 'seedStart': args.seed_start, 'model': args.model,
                      'tieEps': TIE_EPS}}
    with open(os.path.join(args.out, 'p105_vgreedy.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p105_vgreedy.json')


if __name__ == '__main__':
    main()
