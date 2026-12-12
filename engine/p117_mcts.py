# -*- coding: utf-8 -*-
"""
engine/p117_mcts.py —— 诊断性 MCTS（flat Monte Carlo 前瞻）vs 纯规则 AI

目的（用户 P117 件3）：一锤定音区分「状态能预测胜负但策略学不到」是
  (a) 真无策略信号，还是 (b) RL 在长序列稀疏 reward 下 credit assignment 失效。

做法（件2）：
  - 每个出牌决策点：deepcopy 引擎 → 枚举合法动作（legal_use/legal_targets）
    → 每个动作做 K 次 determinized rollout（RuleAI 续完）→ 取胜率最高动作
  - public-info 简化版：rollout 前把对手手牌放回牌堆、洗牌、按原张数重发
    （隐藏对手手牌内容；仍是 perfect-info 引擎上的近似，效力边界见文档）
  - 对手 = 纯 RuleAI；同批 seed 独立起局 N>=60；胜负两侧 + Wilson CI

用法：
  .venv/Scripts/python.exe engine/p117_mcts.py --games 60 --rollouts 30
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS


def legal_actions(game, p):
    out = []
    for c in list(p.hand):
        try:
            ok = game.can_use(p, c, [], as_card=c)
            ok = ok[0] if isinstance(ok, tuple) else ok
        except Exception:
            ok = True
        if not ok:
            continue
        n = getattr(c, 'name', '')
        targets = []
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            cands = [q for q in game.alive_players() if q is not p]
            if n == 'sha' and hasattr(p, 'inRange'):
                cands = [q for q in cands if p.inRange(q)]
            if not cands:
                continue
            targets = cands[:1]
        if n == 'sha' and hasattr(game, 'sha_used_this_turn'):
            try:
                if game.sha_used_this_turn(p) >= game.sha_use_limit(p):
                    continue
            except Exception:
                pass
        out.append((c, targets))
    return out


def find_by_seat(g, seat):
    for q in g.players:
        if getattr(q, 'seat', -1) == seat:
            return q
    return None


def determinize(g2, my_seat, rng):
    """public-info 采样：把非 me 手牌放回牌堆、洗牌、按原张数重发。"""
    me = find_by_seat(g2, my_seat)
    counts = {}
    hidden = []
    for q in g2.players:
        if q is me:
            continue
        counts[q.seat] = len(q.hand)
        hidden.extend(list(q.hand))
        q.hand = []
    g2.pile.extend(hidden)
    rng.shuffle(g2.pile)
    for q in g2.players:
        if q is me:
            continue
        want = counts.get(q.seat, 0)
        for _ in range(want):
            if g2.pile:
                q.hand.append(g2.pile.pop())


class MCTSPolicy(RuleAI):
    def __init__(self, rng=None, rollouts=30, target_seat=0, determinize_on=True):
        super().__init__(rng=rng)
        self.rollouts = rollouts
        self.target_seat = target_seat
        self.det = determinize_on
        self.stats = {'points': 0, 'actions_total': 0, 'rollouts_total': 0, 't': 0.0}

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) != self.target_seat:
            return super().use_phase_action(game, p)
        acts = legal_actions(game, p)
        if not acts:
            return super().use_phase_action(game, p)

        t0 = time.time()
        best, best_wr = None, -1.0
        for (card, targets) in acts:
            won = 0
            n = 0
            for r in range(self.rollouts):
                try:
                    g2 = copy.deepcopy(game)
                    p2 = find_by_seat(g2, self.target_seat)
                    if p2 is None:
                        continue
                    if self.det:
                        determinize(g2, self.target_seat, random.Random(hash((id(game), r)) & 0xffffffff))
                    c2 = None
                    for cc in p2.hand:
                        if (cc.name, cc.number, cc.suit) == (card.name, card.number, card.suit):
                            c2 = cc
                            break
                    if c2 is None:
                        continue
                    t2 = []
                    for tt in targets:
                        q = find_by_seat(g2, getattr(tt, 'seat', -2))
                        if q is not None:
                            t2.append(q)
                    g2.use_card(p2, c2, t2, as_card=c2)
                    g2.strat = RuleAI(rng=random.Random(hash((id(game), r, 7)) & 0xffffffff))
                    res = g2.run_full_game(max_rounds=roll_max_rounds)
                    if res.get('winner') == getattr(p2, 'identity', None):
                        won += 1
                    n += 1
                except Exception:
                    continue
            wr = (won / n) if n else 0.0
            if wr > best_wr:
                best_wr = wr
                best = (card, targets)
        self.stats['points'] += 1
        self.stats['actions_total'] += len(acts)
        self.stats['rollouts_total'] += len(acts) * self.rollouts
        self.stats['t'] += time.time() - t0
        if best is None:
            return super().use_phase_action(game, p)
        card, targets = best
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


def run_arm(games, seed_start, rollouts, arm, roll_max_rounds=200):
    rows = []
    stats = {'points': 0, 'actions_total': 0, 'rollouts_total': 0, 't': 0.0}
    t0 = time.time()
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        if arm == 'mcts':
            pol = MCTSPolicy(rng=rng, rollouts=rollouts, target_seat=0)
        else:
            pol = RuleAI(rng=rng)
        game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        me = find_by_seat(game, 0)
        ident = getattr(me, 'identity', None) if me is not None else None
        won = (winner == ident) if winner is not None else None
        rows.append({'seed': seed, 'identity': ident, 'winner': winner, 'won': won, 'decisiones': len(getattr(game, 'players', []))})
        if arm == 'mcts' and hasattr(pol, 'stats'):
            for k in ('points', 'actions_total', 'rollouts_total', 't'):
                stats[k] += pol.stats.get(k, 0)
        if (i + 1) % 5 == 0 or i == games - 1:
            print(f'[{arm}] {i+1}/{games} 累计 {(time.time()-t0):.0f}s', flush=True)
    return rows, stats, time.time() - t0


def summarize(rows):
    done = [r for r in rows if r['won'] is not None]
    won = sum(1 for r in done if r['won'])
    p, lo, hi = wilson(won, len(done))
    zhu = [r for r in done if r['identity'] == 'zhu']
    fan = [r for r in done if r['identity'] == 'fan']
    return {'games': len(rows), 'done': len(done), 'won': won, 'winRate': p, 'ci': [lo, hi],
            'zhu': {'n': len(zhu), 'won': sum(1 for r in zhu if r['won'])},
            'fan': {'n': len(fan), 'won': sum(1 for r in fan if r['won'])},
            'detail': rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--rollouts', type=int, default=30, help='每个动作的 rollout 次数')
    ap.add_argument('--roll-max-rounds', type=int, default=200, dest='roll_max_rounds')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)

    print(f'[config] games={args.games} rollouts/action={args.rollouts} determinize=public-info', flush=True)
    rowsA, stA, dtA = run_arm(args.games, args.seed_start, args.rollouts, 'mcts', args.roll_max_rounds)
    SA = summarize(rowsA)
    print(f"[mcts] {SA['won']}/{SA['done']} = {SA['winRate']:.3f} CI {SA['ci'][0]:.3f}..{SA['ci'][1]:.3f} "
          f"zhu {SA['zhu']['won']}/{SA['zhu']['n']} fan {SA['fan']['won']}/{SA['fan']['n']} "
          f"耗时 {dtA:.0f}s 决策点={stA['points']} rollout={stA['rollouts_total']}", flush=True)

    rowsB, stB, dtB = run_arm(args.games, args.seed_start, args.rollouts, 'rule')
    SB = summarize(rowsB)
    print(f"[rule] {SB['won']}/{SB['done']} = {SB['winRate']:.3f} CI {SB['ci'][0]:.3f}..{SB['ci'][1]:.3f} "
          f"zhu {SB['zhu']['won']}/{SB['zhu']['n']} fan {SB['fan']['won']}/{SB['fan']['n']} 耗时 {dtB:.0f}s", flush=True)

    diff = SA['winRate'] - SB['winRate']
    print(f'\n胜率差 MCTS−Rule = {diff*100:+.1f}pt')
    out = {'A': SA, 'B': SB, 'diff': diff, 'config': {'games': args.games, 'seedStart': args.seed_start,
           'rolloutsPerAction': args.rollouts, 'determinize': 'public-info'}, 'stats': stA}
    with open(os.path.join(args.out, 'p117_mcts.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p117_mcts.json')


if __name__ == '__main__':
    main()
