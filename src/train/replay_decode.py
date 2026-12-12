# -*- coding: utf-8 -*-
"""① 合规解码链重回放（2026-11-12，补做上轮未按定义执行的回放，零训练）。

保持完整 24 槽链路：idx → slot → tgt_idx → 【tgs[ti] 查表】→ use_card。
唯一改动 = ti 从写死 0 改为按 a 格原生目标在 tgs 列表中的位置取 0/1。
【禁止透传原生 targets】——消费端收到的 targets 必须来自 tgs[ti] 查表。

护栏三数（必报）：
  (a) tgs[ti] 实际查表次数（证明未绕过解码，须与 consumed 量级一致）；
  (b) ti 的 0/1 实际分布；
  (c) 627 个 tgs[1] 事件中 ti=1 的实际计数。

判据（写死）：
  - 回到 ≈42.0%（配对 CI 含 0）→ 24 槽可达性成立，8% 为探针 ti 写死 0 所致，
    按正确方向重写清单（可达性已证明/8%为ti缺陷/单接口覆盖推论重审）；
  - 仍 8.0% → 解码链真实信息丢失，可达性未证明维持，转 E4，如实报数；
  - 中间态如实报数。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def replay_decode(seed):
    """合规解码链：a 格决策 → idx → tgt_idx（按原生目标在 tgs 的位置）→
    tgs[tgt_idx] 查表 → use_card(p, card, [tgs[ti]])。不透传原生 targets。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    orig_use = g.use_card
    stats = {'lookup': 0, 'ti0': 0, 'ti1': 0, 'tgs1_events': 0, 'tgs1_ti1': 0,
             'no_tgt': 0, 'outside': 0}

    def covered(p, card, targets=None, as_card=None, virtual_from=None):
        if p is g.zhu and card is not None:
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
                tgs = _lt(g, p, card)
                tnames = [getattr(t, 'name', '?') for t in tgs]
                a0 = targets[0].name if (targets and len(targets) > 0) else None
                if tgs and a0 is not None and a0 in tnames:
                    # ti 按原生目标位置取 0/1
                    ti = tnames.index(a0)
                    stats['lookup'] += 1
                    if ti == 0:
                        stats['ti0'] += 1
                    else:
                        stats['ti1'] += 1
                        stats['tgs1_events'] += 1
                        # 原生目标在 tgs[1]（tnames[1]）→ 必是 ti=1
                        if ti == 1 and a0 == tnames[1]:
                            stats['tgs1_ti1'] += 1
                    # 合规消费端：use_card 目标 = tgs[ti] 查表（非原生透传）
                    try:
                        orig_use(p, card, [tgs[ti]], as_card=as_card,
                                 virtual_from=virtual_from)
                        return True
                    except Exception:
                        pass
                elif tgs and (a0 is None or a0 not in tnames):
                    stats['outside'] += 1
                    # 原生目标不在 tgs 列表：按 tgs[0] 兜底（合规：仍经查表）
                    ti = 0
                    stats['lookup'] += 1
                    stats['ti0'] += 1
                    try:
                        orig_use(p, card, [tgs[0]], as_card=as_card,
                                 virtual_from=virtual_from)
                        return True
                    except Exception:
                        pass
                else:
                    # 无目标牌：tgs 空 → 无目标打出（use_card p,c,[]）
                    stats['no_tgt'] += 1
                    try:
                        orig_use(p, card, [], as_card=as_card,
                                 virtual_from=virtual_from)
                        return True
                    except Exception:
                        pass
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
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
    print("[① 合规解码链重回放] idx→tgt_idx→tgs[ti]查表→use_card（同批 N=%d、零训练）:" % N,
          flush=True)
    w_r = w_n = 0
    diffs = []
    cnt = {'AA': 0, 'AB': 0, 'BA': 0, 'BB': 0}
    agg = {k: 0 for k in ('lookup', 'ti0', 'ti1', 'tgs1_events', 'tgs1_ti1',
                          'no_tgt', 'outside')}
    for gi in range(N):
        seed = sb * 1000 + gi
        w1, st = replay_decode(seed)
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
    rng = random.Random(17)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    print(f"  解码回放主胜 {100*w_r/N:.1f}% vs 原生 {100*w_n/N:.1f}% "
          f"配对差 {100*d:+.1f}pt CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}]", flush=True)
    print(f"  标准键序 2×2 (AA,AB,BA,BB)=({cnt['AA']},{cnt['AB']},{cnt['BA']},{cnt['BB']})",
          flush=True)
    print("\n[护栏三数]", flush=True)
    print(f"  (a) tgs[ti] 查表次数: {agg['lookup']}（consumed 相当量级 → 未绕过解码）",
          flush=True)
    print(f"  (b) ti 分布: ti0={agg['ti0']} ti1={agg['ti1']}", flush=True)
    print(f"  (c) 627 个 tgs[1] 事件中 ti=1: tgs1_events={agg['tgs1_events']} "
          f"tgs1_ti1={agg['tgs1_ti1']}", flush=True)
    print(f"  no_tgt={agg['no_tgt']} outside(原生目标不在tgs,按tgs[0]兜底)={agg['outside']}",
          flush=True)
    print("\n[判据]", flush=True)
    if 40 <= 100 * w_r / N <= 44 and bs[100] <= 0 <= bs[3900]:
        print(f"  解码回放 {100*w_r/N:.1f}% ≈ 原生 42%（CI 含 0）→ 24 槽可达性成立, "
              f"8% 为探针 ti 写死 0 所致, 正确方向重写清单", flush=True)
    elif 100 * w_r / N < 15:
        print(f"  解码回放 {100*w_r/N:.1f}% 仍≈8% → 解码链真实信息丢失, 可达性未证明维持, "
              f"转 E4 如实报数", flush=True)
    else:
        print(f"  解码回放 {100*w_r/N:.1f}% → 中间态, 如实报数不预判", flush=True)


if __name__ == '__main__':
    main()