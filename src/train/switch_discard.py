# -*- coding: utf-8 -*-
"""③(a) choose_discard 接口行为差异（2026-11-12，零训练、同批、不看主胜）。

固定策略切换：规则弃牌 vs 「弃手牌前 num 张」。
行为差异 = 同 seed 牌局下弃牌批次内容不同的局数（agent_capture=是 的
行为连通性证据）。不判优劣、不看主胜。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def run_discard(seed, policy):
    """policy='firstN'：覆盖实例 choose_discard 为「弃手牌前 num 张」并记录。
    policy='rule'：规则弃牌（不覆盖），同样记录规则选择的批次。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    discards = []

    if policy == 'firstN':
        def firstN(self, game, p, num, area='h', prompt=''):
            if p.identity == 'zhu':
                hand = list(getattr(p, 'hand', []) or [])
                pick = hand[:min(num, len(hand))]
                discards.append([getattr(c, 'name', '?') for c in pick])
                for c in pick:
                    p.hand.remove(c)
                    p.discard.append(c)
                return pick
            return RuleAI.choose_discard(self, game, p, num, area, prompt)
        base.choose_discard = firstN.__get__(base, type(base))
    else:
        orig = base.choose_discard
        def logd(self, game, p, num, area='h', prompt=''):
            r = orig(game, p, num, area, prompt)
            discards.append([getattr(c, 'name', '?') for c in (r or [])])
            return r
        base.choose_discard = logd.__get__(base, type(base))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return discards


def main():
    sb = 20261127
    N = 200
    diff_games = total_games = total_diff = 0
    print("[③(a)] choose_discard 切换前后行为差异（同批 N=%d，零训练、不看主胜）:" % N, flush=True)
    for gi in range(N):
        seed = sb * 1000 + gi
        d_rule = run_discard(seed, 'rule')
        d_fixed = run_discard(seed, 'firstN')
        if not d_rule and not d_fixed:
            continue
        total_games += 1
        n_comp = min(len(d_rule), len(d_fixed))
        diff = sum(1 for i in range(n_comp) if sorted(d_rule[i]) != sorted(d_fixed[i]))
        if diff > 0:
            diff_games += 1
            total_diff += diff
    print(f"  有差异局: {diff_games}/{total_games} ({100*diff_games/max(1,total_games):.1f}%)", flush=True)
    print(f"  平均差异批次: {total_diff/max(1,total_games):.2f} 批/局", flush=True)
    if diff_games > 0:
        print("  → 行为差异 >0：choose_discard 接口被固定策略驱动（agent_capture=是 连通性证据）", flush=True)
    else:
        print("  → 行为差异 =0：接口未接通（策略开关无效）", flush=True)


if __name__ == '__main__':
    main()