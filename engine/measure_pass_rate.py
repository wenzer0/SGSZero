# -*- coding: utf-8 -*-
"""第1步：量化"自愿过牌率"（只加日志，不改规则 AI 逻辑）。

问题背景：DQN 无"过"动作（有牌必打），规则 AI 支持 pass（False）。
对照：同一身体只换选牌，胜率 48%→29% 掉 19 点，且动作空间缺 pass。

方法：规则 AI 当地主打 N 局，每次 use_phase_action：
  - 调用前算"是否有 can_use 合法的牌可打"（legal_available）
  - 调用后记返回（True=打牌/发动，False=过）
统计"有牌可打却返回 False"的比例 = 自愿过牌率。

判据（用户）：
  >25%   动作缺失是主要瓶颈 → 加 pass 最高优先级
  10-25% 有影响但不是全部
  <10%   这条不成立 → 回去做 gap AUC

用法: python engine/measure_pass_rate.py --games 200 --seed 111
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
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed', type=int, default=111)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from engine.cards import Card

    stats = {'phase': 0, 'legal_available': 0, 'passed_with_legal': 0,
             'passed_no_legal': 0, 'acted': 0}

    for i in range(args.games):
        rng = random.Random(args.seed * 1000 + i)
        g = DoudizhuGame(rng=rng, strat=RuleAI(rng=rng), mode='normal')
        g.recorder = None
        strat = g.strat
        orig = strat.use_phase_action

        def wrapped(game, p, _orig=orig, _stats=stats):
            # 调用前：是否有 can_use 合法的牌（空目标 or 有目标）
            legal_ok = False
            for c in list(p.hand):
                card = Card(c.name, getattr(c, 'suit', 'spade'), getattr(c, 'number', 1))
                try:
                    ok0, _ = game.can_use(p, card, [], as_card=card)
                except Exception:
                    ok0 = False
                if ok0:
                    legal_ok = True
                    break
                for q in game.alive_players():
                    if q is p:
                        continue
                    try:
                        okq, _ = game.can_use(p, card, [q], as_card=card)
                    except Exception:
                        okq = False
                    if okq:
                        legal_ok = True
                        break
                if legal_ok:
                    break
            if legal_ok:
                _stats['legal_available'] += 1
            acted = _orig(game, p)
            if not acted:
                if legal_ok:
                    _stats['passed_with_legal'] += 1
                else:
                    _stats['passed_no_legal'] += 1
            else:
                _stats['acted'] += 1
            _stats['phase'] += 1
            return acted

        strat.use_phase_action = wrapped
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        strat.use_phase_action = orig  # 恢复（每局新实例其实不必，但安全）

    st = stats
    n = st['phase']
    print(f"===== 自愿过牌率（规则AI当地主，{args.games}局）=====")
    print(f"出牌阶段 {n}")
    print(f"  有合法牌可打: {st['legal_available']} ({100*st['legal_available']/max(1,n):.0f}%)")
    print(f"  有牌却过(pass): {st['passed_with_legal']} "
          f"→ 自愿过牌率 {100*st['passed_with_legal']/max(1,st['legal_available']):.0f}%")
    print(f"  无牌过: {st['passed_no_legal']}")
    print(f"  出牌/发动: {st['acted']}")
    vol = 100 * st['passed_with_legal'] / max(1, st['legal_available'])
    if vol > 25:
        print(f"→ >25% 动作缺失是主要瓶颈 → 加 pass 动作最高优先级")
    elif vol >= 10:
        print(f"→ 10-25% 有影响但不是全部")
    else:
        print(f"→ <10% 这条不成立 → 回去做 gap AUC")


if __name__ == '__main__':
    main()