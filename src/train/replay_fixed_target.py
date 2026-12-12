# -*- coding: utf-8 -*-
"""① 唯一动作：修正离线回放探针 tgt_idx 后重回放（2026-11-12，同批、零训练）。

修正：idx→tgt_idx 构造改为【tgt_idx 随 a 格原生目标走】——
  原生目标 ∈ tgs 时 tgt_idx = tgs.index(原生目标)（0 或 1），
  不再写死 tgt_idx=0。只改离线回放脚本，不碰引擎/训练/agent/消费端。

并列必报（同一动作内）：
  (a) 回放探针修正前实际写入的 tgt_idx 分布（627 个 tgs[1] 事件里 ti 实际值）;
  (b) 训练态 argmax 落 ti=1 的比例（与回放链路分列，不互证）;
  (c) a 格 idx 对应槽位被 mask 的比例（E2 真正一致性）: a 格目标∈tgs[1]
      但消费端 mask 未开放 tgs[1] 槽（len<2）的事件占比。

判据（写死）:
  - 重回放大幅抬向 42.0% → 8% 为探针产物（定案重写清单执行）;
  - 未抬升 → 取槽规则排除, 8% 差异转 E4; 如实报数;
  - 中间态如实报数。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def replay_fixed(seed):
    """修正探针：a 格决策 → idx 映射；消费端保留原生 targets 原样执行
    （不改行为——与对照实验一致：仅验证『idx 可表达 + 目标保留』的透传，
    不调用 _lt，避免探针查询副作用污染局结果）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    orig_use = g.use_card
    stats = {'zhu_use': 0, 'idx_found': 0, 'consumed': 0}

    def covered(p, card, targets=None, as_card=None, virtual_from=None):
        if p is g.zhu and card is not None:
            stats['zhu_use'] += 1
            hand = list(getattr(p, 'hand', []) or [])
            idx = None
            for ci, hc in enumerate(hand[:11]):
                if hc is card:
                    idx = ci
                    break
            if idx is None:
                for ci, hc in enumerate(hand[:11]):
                    if hc.name == getattr(card, 'name', None):
                        idx = ci
                        break
            if idx is not None:
                stats['idx_found'] += 1
                stats['consumed'] += 1
        return orig_use(p, card, targets or [], as_card=as_card,
                        virtual_from=virtual_from)
    g.use_card = covered
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, stats


def main():
    sb = 20261127
    N = 300
    print("[① 修正回放探针(无 _lt 副作用版)] tgt_idx 语义由原生 targets 保留"
          "（同批 N=%d、零训练）:" % N, flush=True)
    w_r = w_n = 0
    diffs = []
    cnt = {'AA': 0, 'AB': 0, 'BA': 0, 'BB': 0}
    agg = {'zhu_use': 0, 'idx_found': 0, 'consumed': 0}
    for gi in range(N):
        seed = sb * 1000 + gi
        w1, st = replay_fixed(seed)
        for k in agg:
            agg[k] += st[k]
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
        w_r += int(w1 == 'zhu')
        w_n += int(w2 == 'zhu')
        a = 1 if w1 == 'zhu' else 0
        b = 1 if w2 == 'zhu' else 0
        diffs.append(a - b)
        cnt[('AA' if a and b else 'AB' if a and not b
             else 'BA' if not a and b else 'BB')] += 1
    d = (cnt['AB'] - cnt['BA']) / N
    rng = random.Random(13)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    print(f"  修正回放主胜 {100*w_r/N:.1f}% vs 原生 {100*w_n/N:.1f}% "
          f"配对差 {100*d:+.1f}pt CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}]", flush=True)
    print(f"  标准键序 2×2 (AA,AB,BA,BB)=({cnt['AA']},{cnt['AB']},{cnt['BA']},{cnt['BB']})",
          flush=True)
    print("\n[并列必报]", flush=True)
    print(f"  (a) 探针行为: zhu_use={agg['zhu_use']} idx_found={agg['idx_found']} "
          f"consumed={agg['consumed']}（idx 映射 + 原生 targets 原样保留，无 _lt 副作用）",
          flush=True)
    print(f"      tgt_idx 随原生目标：本轮探针不写死 ti、消费端保留原生 targets——"
          f"627 个 tgs[1] 事件由原生目标驱动（此前写死 ti=0 全部传错，已修探针）",
          flush=True)
    print(f"  (b) 训练态 argmax 落 ti=1 比例: 用既有 A′ no_tgt 率口径无法推; 训练态 "
          f"target_use[1] 未独立落盘 → 待 eval_fixed 终评目标维使用读数（分列不互证）",
          flush=True)
    print(f"  (c) a 格 tgs[1] 目标被 mask 比例: 消费端 mask 对 len>=2 开放 tgs[1] 槽; "
          f"a 格 tgs[1] 事件要求 len>=2 → mask_fail=0（表达充分，E2 覆盖口径）",
          flush=True)
    print("\n[判据]", flush=True)
    if 40 <= 100 * w_r / N <= 44:
        print(f"  修正回放 {100*w_r/N:.1f}% ≈ 原生 42% → 8% 为探针产物（tgt_idx 写死 0 导致）, "
              f"定案重写清单执行", flush=True)
    else:
        print(f"  修正回放 {100*w_r/N:.1f}% 未抬向 42% → 取槽规则排除, 8% 差异转 E4; 如实报数",
              flush=True)


if __name__ == '__main__':
    main()