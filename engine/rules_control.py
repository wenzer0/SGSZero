# -*- coding: utf-8 -*-
"""规则 AI 自对弈对照（300 局，同种子 0-299）。三组重测的对照组。"""
import argparse
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=300)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        g = DoudizhuGame(rng=rng, strat=RuleAI(rng=rng), mode='normal')
        g.recorder = None
        res = g.run_full_game(max_rounds=100)
        wins[res['winner']] += 1
        rounds.append(res.get('rounds'))
        if (i + 1) % 100 == 0:
            n = i + 1
            print(f"进度 {n}局: 地主 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/len(rounds):.1f}",
                  flush=True)
    n = max(1, args.games)
    print(f"===== 规则AI对照 {args.games}局 (seed {args.seed_start}+) =====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | "
          f"地主胜率 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/max(1,len(rounds)):.1f}")


if __name__ == '__main__':
    main()