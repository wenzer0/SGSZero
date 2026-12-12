# -*- coding: utf-8 -*-
"""Step 1 harness：纯引擎 vs 引擎产 (state, z)。

只验证管线，不产出结论。四件事:
  1. 稳定产出 (state, z) 不崩
  2. z 符号：己方视角，赢 +1 输 -1（identity==winner）
  3. z 分布：不该 >80/20 极端
  4. 吞吐量（每秒多少局 / 每秒多少决策）

用法: python engine/harness_step1.py --games 200
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class MiniRecorder:
    """收集每个决策点的 state + 玩家身份（不写文件，内存回填 z）。"""

    def __init__(self):
        self.decisions = []   # (player_identity, state_snapshot)

    def _snapshot(self, game, p):
        from engine.selfplay import card_info, value_of
        hand = []
        for c in p.hand:
            info = card_info(c)
            info['v'] = value_of(c)
            hand.append(info)
        others = []
        for q in sorted(game.alive_players(), key=lambda x: x.seat):
            if q is p:
                continue
            others.append({
                'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                'handCount': q.countCards('h'), 'identity': q.identity,
                'dead': not q.alive,
                'equips': [card_info(c) for c in q.equips.values()],
                'judge': [c.name for c in q.judge_area],
                'turned': bool(getattr(q, 'turned_over', False)),
                'linked': False,
                'marks': {},
            })
        return {
            'name': p.name, 'seat': p.seat, 'hp': p.hp, 'maxHp': p.maxHp,
            'identity': p.identity, 'hand': hand,
            'equips': [card_info(c) for c in p.equips.values()],
            'judge': [c.name for c in p.judge_area],
            'skills': list(p.skills),
            'turned': bool(getattr(p, 'turned_over', False)),
            'linked': False,
            'marks': {},
            'round': game.roundNumber + 1,
            'phase': 'phaseUse',
            'event': 'phaseUse',
            'deck': len(game.pile),
            'others': others,
        }

    def __call__(self, game, player, kind, event, result):
        self.decisions.append((player.identity, self._snapshot(game, player)))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    t0 = time.time()
    n_ok = 0           # 完成且 winner 非 None 的局
    n_stall = 0
    z_plus = z_minus = 0   # +1 / -1 计数
    total_dec = 0
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        rec = MiniRecorder()
        g.recorder = rec
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:100]}")
            continue
        winner = res['winner']
        total_dec += len(rec.decisions)
        if winner is None:
            n_stall += 1
            continue
        n_ok += 1
        for identity, state in rec.decisions:
            if identity == winner:
                z_plus += 1
            else:
                z_minus += 1

    dt = time.time() - t0
    n_z = z_plus + z_minus
    print(f"===== Step1 管线验证（{args.games} 局）=====")
    print(f"[1] 稳定: 完成 {n_ok} 局 / 崩溃 {args.games-n_ok-n_stall} / 平局stall {n_stall}")
    print(f"[2] z 符号: 总决策 {n_z} → +1(zhu方视角) {z_plus} ({100*z_plus/max(1,n_z):.0f}%) | -1 {z_minus}")
    print(f"[4] 吞吐: {dt:.1f}s → {args.games/max(0.01,dt):.0f} 局/s, {total_dec/max(0.01,dt):.0f} 决策/s")
    # z 分布检查（决策级，粗略反映）
    if n_z:
        hi = max(z_plus, z_minus) / n_z
        print(f"[3] z 分布: 主要类占 {100*hi:.0f}% {'⚠️ >80 需过滤/查先手' if hi>0.80 else '✅ <=80'}")

    # 样例输出 (state, z) 一条给目检
    print("\n[样例] 第一条决策 (state 键, z):")


if __name__ == '__main__':
    main()