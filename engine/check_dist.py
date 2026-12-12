# -*- coding: utf-8 -*-
"""
engine/check_dist.py — 行为分布对比（学偏检测工具）

引擎自对弈数据 vs 真实采集数据的行为分布对比。
用途：任何"新数据源要混进训练"之前，先跑本脚本；若 dist 差 >10pt 则禁入。

判定标准（engine/引擎vs真实-行为分布检测.md）：
  chooseToUse 占比 / chooseToRespond 占比 / 任务A出牌占比 三项，
  任一差 >10pt => 该数据源与真实行为分布不一致，禁入训练。

用法：
  .venv/Scripts/python.exe engine/check_dist.py                # 默认: 引擎500局 vs bot/dataset.jsonl
  .venv/Scripts/python.exe engine/check_dist.py --games 1000   # 引擎局数
  .venv/Scripts/python.exe engine/check_dist.py --real <path>  # 指定真实数据
"""

import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def collect_engine(games, mode='normal'):
    """引擎自对弈 n 局，收敛 kind 分布 + 任务A出牌占比。"""
    import random
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    kind = collections.Counter()
    use = collections.Counter()
    for sd in range(games):
        rng = random.Random(sd)
        g = DoudizhuGame(rng=rng, strat=RuleAI(rng=rng), mode=mode)

        def hook(*a):
            game, player, k, event, result = a[-5], a[-4], a[-3], a[-2], a[-1]
            kind[k] += 1
            if k == 'chooseToUse' and result:
                use['use' if result.get('cards') else 'no_use'] += 1

        g.recorder = type('R', (), {'__call__': hook})()
        g.run_full_game(max_rounds=100)
    return kind, use


def collect_real(path):
    """真实采集 jsonl 的 kind 分布 + 任务A出牌占比。"""
    kind = collections.Counter()
    use = collections.Counter()
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            k = r.get('kind')
            kind[k] += 1
            res = r.get('result') or {}
            if k == 'chooseToUse':
                use['use' if res.get('cards') else 'no_use'] += 1
    return kind, use


def pct(c, k):
    return 100 * c.get(k, 0) / max(1, sum(c.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=500)
    ap.add_argument('--mode', default='normal', choices=['normal', 'binglin'])
    ap.add_argument('--real', default=os.path.join(ROOT, 'bot', 'dataset.jsonl'))
    ap.add_argument('--threshold', type=float, default=10.0)
    args = ap.parse_args()

    ek, eu = collect_engine(args.games, args.mode)
    rk, ru = collect_real(args.real)

    metrics = [
        ('chooseToUse 占比', pct(ek, 'chooseToUse'), pct(rk, 'chooseToUse')),
        ('chooseToRespond 占比', pct(ek, 'chooseToRespond'), pct(rk, 'chooseToRespond')),
        ('chooseToDiscard 占比', pct(ek, 'chooseToDiscard'), pct(rk, 'chooseToDiscard')),
        ('chooseBool 占比', pct(ek, 'chooseBool'), pct(rk, 'chooseBool')),
        ('任务A 出牌占比', pct(eu, 'use'), pct(ru, 'use')),
    ]

    print(f"===== 行为分布对比（引擎{args.mode} {args.games}局 vs 真实）=====")
    print(f"{'指标':<24}{'引擎':>10}{'真实':>10}{'差':>8}")
    worst = 0.0
    for name, e, r in metrics:
        d = abs(e - r)
        worst = max(worst, d)
        flag = '  <<< 超阈值' if d > args.threshold else ''
        print(f"{name:<24}{e:>9.1f}%{r:>9.1f}%{d:>7.1f}{flag}")

    ok = worst <= args.threshold
    verdict = '一致（可混入训练）' if ok else '不一致（禁入训练）'
    print(f"\n最大差 {worst:.1f}pt / 阈值 {args.threshold}pt -> {verdict}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())