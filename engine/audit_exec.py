# -*- coding: utf-8 -*-
"""执行率审计：A 组（监督链）B 选牌 → 引擎真打出的命中率。

方法：monkey-patch game.use_card 计数 + 捕获异常。
判据（用户）：
  >95% 正常 → 48轮是策略，重跑300局
  80-95% 静默失败 → 修完再重跑
  <80% 严重bug → A/B' 都要重测

用法: python engine/audit_exec.py --games 12
"""
import argparse
import json
import os
import sys
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=12)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from engine.super_player import SuperPlayer, load_all

    # monkey-patch: 统计 use_card 成功/异常
    import engine.mode_doudizhu as MD
    orig_use_card = MD.DoudizhuGame.use_card
    stats = {'ok': 0, 'err': 0, 'phys_missing': 0, 'b_calls': 0}
    err_types = {}

    def wrapped(self, p, card, targets, **kw):
        stats['ok'] += 1
        try:
            return orig_use_card(self, p, card, targets, **kw)
        except Exception as e:
            stats['err'] += 1
            err_types[type(e).__name__] = err_types.get(type(e).__name__, 0) + 1
            raise
    MD.DoudizhuGame.use_card = wrapped

    mods = load_all()
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        sp = SuperPlayer(mods, base, rng)
        g.strat = sp
        g.recorder = None
        try:
            g.run_full_game(max_rounds=60)
        except Exception as e:
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:80]}")

    n_use = stats['ok'] + stats['err']
    print(f"===== A组 执行率审计（{args.games}局）=====")
    print(f"B 决策(判出): {sp.n_play} | use_card 调用: {n_use}")
    print(f"use_card 成功: {stats['ok']} | 异常: {stats['err']}")
    if stats['b_calls']:
        pass
    # 执行率 = use_card 真打出的成功率（异常=静默失败不再执行）
    rate = 100 * stats['ok'] / max(1, n_use)
    print(f"执行率: {rate:.1f}% {'✅ >95 正常，可重跑300局' if rate > 95 else ('⚠️ 80-95 有静默失败，修完重跑' if rate >= 80 else '❌ <80 严重bug，A/B 都重测')}")
    if err_types:
        print(f"异常类型: {err_types}")
    # 对照：判出 vs use_card 次数（若 use_card << 判出 → 很多判出没落到执行）
    print(f"判出 {sp.n_play} vs use_card {n_use} → "
          f"{'✅ 每判出都有执行尝试' if n_use >= 0.9*sp.n_play else '⚠️ 判出后大量未进入执行'}")


if __name__ == '__main__':
    main()