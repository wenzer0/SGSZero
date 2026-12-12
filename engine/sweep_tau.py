# -*- coding: utf-8 -*-
"""τ 搜索：不同操作点 × 整局胜率（+对照组）。
用法: python engine/sweep_tau.py --games 60 --taus "0.40,0.45,0.50,0.55,0.59"
"""
import argparse
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--taus', default='0.40,0.45,0.50,0.55,0.59')
    args = ap.parse_args()
    taus = [float(x) for x in args.taus.split(',')]
    seeds = list(range(args.seed_start, args.seed_start + args.games))

    from engine.sim_sha_game import run_games, load_sha_decider

    print(f"===== τ 搜索（{args.games}局/点, 同种子）=====", flush=True)
    run_games(args.games, seeds, None, label='对照组(全AI)')
    for tau in taus:
        sha = load_sha_decider(tau=tau)
        run_games(args.games, seeds, sha, label=f'出杀专家τ={tau:.2f}')
        sys.stdout.flush()


if __name__ == '__main__':
    main()