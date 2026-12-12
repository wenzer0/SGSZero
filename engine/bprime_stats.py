# -*- coding: utf-8 -*-
"""B' 组消融补充：出牌量/局 + 胜负局时长分布。

用法（复用 v_rerank_player，只在主循环里记录）：
  python engine/bprime_more_stats.py --games 100
"""
import argparse
import os
import random
import sys
import collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--use-random-v', action='store_true',
                    help='随机初始化的 V(s)（不训练）消融对照组 C')
    args = ap.parse_args()

    import torch
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from engine.v_rerank_player import VRerankPlayer, load_all
    from src.train.train_value import ValueNet
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer

    mods, vmodel, tok, v10 = load_all()
    if args.use_random_v:
        # 随机初始化 V(s)：不加载训练权重
        vmodel = ValueNet(len(v10))
        vmodel.eval()
        if torch.cuda.is_available():
            vmodel = vmodel.cuda()
        tag = 'C组(随机V)'
    else:
        tag = 'B组(V训练)'

    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds_zhu_win = []
    rounds_fan_win = []
    rounds_draw = []
    plays_total = 0
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        vp = VRerankPlayer(mods, base, rng, vmodel, tok, v10)
        g.strat = vp
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        w = res.get('winner')
        wins[w] += 1
        rnd = res.get('rounds')
        if w == 'zhu':
            rounds_zhu_win.append(rnd)
        elif w == 'fan':
            rounds_fan_win.append(rnd)
        else:
            rounds_draw.append(rnd)
        plays_total += vp.n_play
    n = max(1, args.games)
    import statistics
    print(f"===== {tag}（{args.games}局, seed {args.seed_start}）=====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | 地主胜率 {100*wins['zhu']/n:.0f}%")
    if rounds_zhu_win:
        print(f"地主胜局时长: {statistics.mean(rounds_zhu_win):.1f} 轮 (n={len(rounds_zhu_win)})")
    if rounds_fan_win:
        print(f"农民胜局时长: {statistics.mean(rounds_fan_win):.1f} 轮 (n={len(rounds_fan_win)})")
    if args.use_random_v:
        print(f"出牌量: {plays_total/max(1,args.games):.0f} 张/局")


if __name__ == '__main__':
    main()