# -*- coding: utf-8 -*-
"""
p119b_binglin_audit.py —— 复核 P119 评估局有多少被 binglin "第3轮地主活即胜" 规则钉死
复现 P119 base：seed 1234 初始化 actor，同批 seed 950000..950119，level='L2' 对手，mode='binglin'
分类每局终结原因：
  - 'zhu_dead'        : 地主死 → 农民胜（真 Elimination）
  - 'fan_all_dead'    : 农民全灭，只剩地主 → 地主胜（真 Elimination）
  - 'binglin_r3_force': rounds>=3 且地主活且还有农民活 → binglin 保护分支强制地主胜（与策略无关）
  - 'other'           : 其他
"""
import os, sys, random, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.mode_doudizhu import DoudizhuGame
from engine.p118_douzero_repro import Actor
from engine.p119_curriculum import CurriculumPolicy


def classify(res):
    winner = res.get('winner')
    rounds = res.get('rounds')
    players = res.get('players', [])
    zhu = [p for p in players if p.get('identity') == 'zhu']
    fan = [p for p in players if p.get('identity') == 'fan']
    zhu_alive = any(p.get('alive') for p in zhu)
    fan_alive = any(p.get('alive') for p in fan)
    if winner == 'fan':
        return 'zhu_dead', rounds, zhu_alive, fan_alive
    if winner == 'zhu':
        if not fan_alive:
            return 'fan_all_dead', rounds, zhu_alive, fan_alive
        if rounds >= 3 and zhu_alive:
            return 'binglin_r3_force', rounds, zhu_alive, fan_alive
        return 'zhu_other', rounds, zhu_alive, fan_alive
    return 'none', rounds, zhu_alive, fan_alive


def run(mode, actor, games=120, seed_start=950000):
    rows = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        pol = CurriculumPolicy(rng=rng, actor=actor, critic=None, level='L2',
                               explore=False, temp=0.0)
        game = DoudizhuGame(rng=rng, strat=pol, mode=mode)
        res = game.run_full_game(max_rounds=200)
        cat, rounds, za, fa = classify(res)
        me = [p for p in game.players if getattr(p, 'seat', -1) == 0][0]
        ident = getattr(me, 'identity', None)
        rows.append({'seed': seed, 'mode': mode, 'identity': ident, 'winner': res.get('winner'),
                     'rounds': rounds, 'zhu_alive': za, 'fan_alive': fa, 'cat': cat,
                     'won': (res.get('winner') == ident) if res.get('winner') else None})
    return rows


def main():
    torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)
    actor = Actor()  # 随机初始化，与 P119 base 完全同构，未训练
    out = {}
    for mode in ('binglin', 'normal'):
        rows = run(mode, actor)
        cats = {}
        for r in rows:
            cats[r['cat']] = cats.get(r['cat'], 0) + 1
        done = [r for r in rows if r['won'] is not None]
        won = sum(1 for r in done if r['won'])
        forced = cats.get('binglin_r3_force', 0)
        # 被强制局里，地主身份的胜率贡献
        forced_won = sum(1 for r in rows if r['cat'] == 'binglin_r3_force' and r['won'])
        out[mode] = {
            'games': len(rows), 'done': len(done), 'won': won,
            'winRate': round(won / max(1, len(done)), 4),
            'cats': cats,
            'forced_games': forced,
            'forced_frac': round(forced / max(1, len(rows)), 4),
            'forced_won': forced_won,
            'zhu': {'n': sum(1 for r in done if r['identity'] == 'zhu'),
                    'won': sum(1 for r in done if r['identity'] == 'zhu' and r['won'])},
            'fan': {'n': sum(1 for r in done if r['identity'] == 'fan'),
                    'won': sum(1 for r in done if r['identity'] == 'fan' and r['won'])},
            'rounds_hist': {str(k): sum(1 for r in rows if r['rounds'] == k)
                            for k in sorted(set(r['rounds'] for r in rows))},
        }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'p119b_binglin_audit.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print('saved', path)


if __name__ == '__main__':
    main()
