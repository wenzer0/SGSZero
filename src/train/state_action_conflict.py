# -*- coding: utf-8 -*-
"""① state→action 标签冲突率判别（2026-11-12，纯离线零训练）。

把 a 格与 c 格的 (encode_state, 24 槽 action) 对按 encode_state 分组：
  唯一 state 数、同 state 对应多个不同 action 占比（冲突率）、
  条件熵 H(A|S)、多数类占比（=理论 holdout 上限）、
  24 槽动作分布与类别不平衡度。与实测 holdout (a格 30-32% / c格 98%) 对齐。

判据（写死）：
  - a 格冲突率显著高于 c 格、理论上限贴近 30-32%
    → 状态表示信息不足（同一 encode_state 对应多个 a 格动作），下一步改 state 编码；
  - a 格冲突率低、理论上限远高于 30-32% → 标签近似确定性函数，才查网络容量/优化器；
  - 中间态如实报数。
"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from collections import Counter, defaultdict
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, state_vec, _lt


def collect_pairs(which, seedbase, per=800):
    """采集 (encode_state_tuple, action24) 对。which='a'（规则出牌+目标打分）
    或 'c'（规则出牌+tgs0）。action24 = card_idx*2 + tgt_idx（无目标牌→ci*2）。"""
    pairs = []
    alld = None
    for gi in range(per):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        use_c = (which == 'c')
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, c in enumerate(hand[:11]):
                    if c is card:
                        idx = ci
                        break
                if idx is None:
                    for ci, c in enumerate(hand[:11]):
                        if c.name == getattr(card, 'name', None):
                            idx = ci
                            break
                if idx is not None:
                    tgs = _lt(g, p, card)
                    tgt_idx = 0
                    if not use_c and targets and tgs and len(tgs) >= 2 and \
                            tgs.index(targets[0]) == 1:
                        tgt_idx = 1
                    elif use_c:
                        tgt_idx = 0  # c 格固定 tgs[0]
                    st = tuple(float(x) for x in state_vec(g, p))
                    pairs.append((st, idx * 2 + tgt_idx))
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        if use_c:
            def c_use(p, card, targets=None, as_card=None, virtual_from=None):
                if p is g.zhu and card is not None:
                    tgs = _lt(g, p, card)
                    targets = [tgs[0]] if tgs else []
                # 复用探针记录 c 固定 tgs0
                r = probe(p, card, targets, as_card, virtual_from) if p is g.zhu else \
                    orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
                return r
            g.use_card = c_use
        else:
            g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return pairs


def analyze(which, pairs):
    n = len(pairs)
    by_state = defaultdict(set)
    act_hist = Counter()
    for st, act in pairs:
        by_state[st].add(act)
        act_hist[act] += 1
    n_unique = len(by_state)
    conflict_states = sum(1 for s, acts in by_state.items() if len(acts) > 1)
    # 条件熵 H(A|S)
    H = 0.0
    for st, acts in by_state.items():
        c = Counter(a for _, a in pairs if _ == st)
        # 直接按 state→action 计数
    # 更准: 用 by_state 但在每 state 内统计 action 频次
    state_act_count = defaultdict(Counter)
    for st, act in pairs:
        state_act_count[st][act] += 1
    H = 0.0
    for st, cnt in state_act_count.items():
        tot = sum(cnt.values())
        hs = 0.0
        for v in cnt.values():
            pv = v / tot
            hs -= pv * math.log2(pv)
        H += (tot / n) * hs
    # 多数类占比 = 理论 holdout 上限（按 state 分组后每 state 多数类）
    maj = 0
    for st, cnt in state_act_count.items():
        maj += max(cnt.values())
    maj_share = maj / n
    # 类别不平衡
    act_dist = {k: v for k, v in sorted(act_hist.items(), key=lambda x: -x[1])}
    n_act = len(act_hist)
    top1_share = act_hist.most_common(1)[0][1] / n if act_hist else 0
    print(f"[{which}] 样本 n={n} 唯一state={n_unique} "
          f"冲突state(同state多action)={conflict_states} "
          f"占比={100*conflict_states/max(1,n_unique):.1f}% "
          f"条件熵H(A|S)={H:.3f}bit 多数类(=理论上限)={100*maj_share:.1f}% "
          f"动作类别数={n_act} 顶部动作占比={100*top1_share:.1f}%", flush=True)
    return {'n': n, 'n_state': n_unique, 'conflict': conflict_states,
            'conflict_pct': 100 * conflict_states / max(1, n_unique),
            'H_cond': H, 'maj_share': 100 * maj_share,
            'n_actions': n_act, 'top1_share': 100 * top1_share}


def main():
    sb = 20261127
    print("[冲突率判别] a 格 vs c 格 state→action 标签（24 槽，同批采集）:", flush=True)
    pa = collect_pairs('a', sb, per=800)
    ra = analyze('a', pa)
    pc = collect_pairs('c', sb, per=800)
    rc = analyze('c', pc)
    print("\n[判据]", flush=True)
    print(f"  a 格冲突率 {ra['conflict_pct']:.1f}% vs c 格 {rc['conflict_pct']:.1f}%", flush=True)
    print(f"  a 格理论上限(多数类) {ra['maj_share']:.1f}% vs 实测 holdout 30-32%", flush=True)
    print(f"  c 格理论上限 {rc['maj_share']:.1f}% vs 实测 holdout 98%", flush=True)
    if ra['conflict_pct'] > rc['conflict_pct'] * 1.5 or \
            abs(ra['maj_share'] - 31) < 10:
        print("  → a 格冲突率显著高于 c 格 / 理论上限贴近 30-32% → 状态表示信息不足，"
              "下一步改 state 编码", flush=True)
    elif ra['conflict_pct'] < 5 and ra['maj_share'] > 60:
        print("  → a 格冲突率低、理论上限远高于 30-32% → 标签近似确定性函数，查网络容量", flush=True)
    else:
        print("  → 中间态，如实报数不判方向", flush=True)


if __name__ == '__main__':
    main()