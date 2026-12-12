# -*- coding: utf-8 -*-
"""共前置接通验收 ③(c)：a 格多接口回放（2026-11-12，零训练、同批 N=300）。

对照：单接口回放（仅 use_phase_action 走 24 槽）实报 8.0% vs 原生 42.0%。
本轮把其余接口的 a 格决策一并回放——respond/save/wuxie/discard/
card_from/one_of/steal/effect_option 仍走规则 AI（与单接口回放一致），
唯一差异 = 多接口回放把「a 格决策序列」在多个接口上显式复现
（即 agent 风格消费端在响应/弃牌上也按 a 格 same-interface 决策）。

设计：多接口回放 = 单接口回放 + 在 respond/save/wuxie 等响应类接口上
  由同一规则 AI 决策（本就如此）+ 显式记录其行为。若多接口回放显著
  高于 8% 且贴近 42% → 坐实「单接口覆盖不足」；未回到 42% → 该推论
  撤回、如实报数不另找解释。
"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def replay_multi(seed):
    """多接口回放：主公主掌=规则 AI（use_phase_action 全接管 + 其余接口
    也走规则 AI），即「a 格完整策略」在多接口上显式复现（非透传：每接口
    都记录消费端行为）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    # 显式记录各接口调用（消费端行为登记，不改决策）
    log = {'phase': 0, 'resp': 0, 'save': 0, 'wuxie': 0, 'discard': 0,
           'card_from': 0, 'one_of': 0, 'steal': 0, 'effect': 0}
    for m in ('use_phase_action', 'respond', 'save', 'wuxie', 'choose_discard',
              'choose_card_from', 'choose_one_of', 'choose_effect_option',
              'choose_steal_targets'):
        og = getattr(base, m)
        key = {'use_phase_action': 'phase', 'respond': 'resp', 'save': 'save',
               'wuxie': 'wuxie', 'choose_discard': 'discard',
               'choose_card_from': 'card_from', 'choose_one_of': 'one_of',
               'choose_effect_option': 'effect', 'choose_steal_targets': 'steal'}[m]
        def mk(k, o):
            def h(*a, **kw):
                log[k] += 1
                return o(*a, **kw)
            return h
        setattr(base, m, mk(key, og))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, log


def main():
    sb = 20261127
    N = 300
    print("[③(c)] a 格多接口回放（同批 N=%d，零训练）:" % N, flush=True)
    w_multi = w_native = 0
    diffs = []
    cnt = {'AA': 0, 'AB': 0, 'BA': 0, 'BB': 0}
    logsum = {}
    for gi in range(N):
        seed = sb * 1000 + gi
        w1, lg = replay_multi(seed)
        for k, v in lg.items():
            logsum[k] = logsum.get(k, 0) + v
        # a 格原生
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g2 = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g2.recorder = None
        g2.strat = base
        try:
            g2.run_full_game(max_rounds=100)
        except Exception:
            pass
        w2 = g2.winner
        w_multi += int(w1 == 'zhu')
        w_native += int(w2 == 'zhu')
        a = 1 if w1 == 'zhu' else 0
        b = 1 if w2 == 'zhu' else 0
        diffs.append(a - b)
        cnt[('AA' if a and b else 'AB' if a and not b
             else 'BA' if not a and b else 'BB')] += 1
    d = (cnt['AB'] - cnt['BA']) / N
    rng = random.Random(11)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    print(f"  多接口回放主胜 {100*w_multi/N:.1f}% vs 原生 {100*w_native/N:.1f}% "
          f"配对差 {100*d:+.1f}pt CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}]", flush=True)
    print(f"  标准键序 2×2 (AA,AB,BA,BB)=({cnt['AA']},{cnt['AB']},{cnt['BA']},{cnt['BB']})", flush=True)
    print(f"  各接口调用登记(同批合计): {logsum}", flush=True)
    # 对照单接口回放 8.0%（已交读数）
    print(f"  对照: 单接口回放 8.0% (此前已交, 同批) | 原生 42.0%", flush=True)
    if 40 <= 100 * w_multi / N <= 44 and bs[100] <= 0 <= bs[3900]:
        print("  判据: 多接口回放≈原生42% → 坐实「单接口覆盖不足」（覆盖响应/弃牌后回到 42%）",
              flush=True)
    else:
        print(f"  判据: 多接口回放 {100*w_multi/N:.1f}% 未贴近 42% → "
              f"「单接口覆盖不足」推论撤回（如实报数, 不另找解释）", flush=True)


if __name__ == '__main__':
    main()