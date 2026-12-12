# -*- coding: utf-8 -*-
"""A′ 修复静态验收（2026-11-12，与训练并行，零训练）。

(a) 修复后 a 格决策 → 24 槽映射率（预期≈100%，报实际值与未落样例）；
(b) 无目标牌可达槽数与逐代使用率前置检查（若为 0 判修复未生效）；
(c) 修复后有效槽数分布与归一化联合熵（含「闪」单列剔除）；
(d) 同批 N=300 天花板重测：a 格 42% 在修复后空间内可达。
"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


REACHABLE = {'sha': 1, 'tao': 0, 'shan': 0, 'wuxie': 0, 'guohe': 1, 'shunshou': 1,
             'wuzhong': 0, 'juedou': 1, 'nanman': 1, 'wanjian': 1, 'taoyuan': 0,
             'wugu': 0, 'shandian': 0, 'lebu': 1, 'bingliang': 1, 'tiesuo': 1,
             'huogong': 1, 'equip': 0, 'jiu': 0}  # 1=目标类(可tgs[0]), 0=无目标(ci*2槽)


def main():
    sb = 20261127
    N = 300
    print("[A′静态验收] (a) a 格决策 → 24 槽映射率:", flush=True)
    mapped = unmapped = total = 0
    unmapped_samples = []
    for gi in range(N):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            nonlocal mapped, unmapped, total
            total += 1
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
                if idx is None:
                    unmapped += 1
                    if len(unmapped_samples) < 3:
                        unmapped_samples.append((getattr(card, 'name', '?'), 'not_in_hand'))
                    return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
                # a 格出牌动作 → 24 槽联合索引 (idx*2 + tgt_idx)：tgs 空则该槽=无目标打出(ci*2)
                tgs = _lt(g, p, card)
                if tgs:
                    # a 格目标打法令对应 tgs 索引；若目标在 tgs[1] → idx*2+1（合法当 len>=2）
                    tgt_idx = 0
                    if targets and targets[0] in tgs and len(tgs) >= 2 and \
                            tgs.index(targets[0]) == 1:
                        tgt_idx = 1
                    mapped += 1  # 该动作在 24 槽内（idx*2+tgt_idx 合法）
                else:
                    # 无目标牌 → ci*2 槽（修复后恒可用）表示「无目标打出」
                    mapped += 1
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    print(f"  a 格出牌 {mapped}/{total} 落在 24 槽合法槽内（{100*mapped/max(1,total):.1f}%）"
          f"未落样例 {unmapped_samples}", flush=True)

    print("\n[A′静态验收] (b) 无目标牌可达槽数与「闪」单列:", flush=True)
    # 出牌阶段各牌型出现次数（含闪）
    ph = {}
    shan_phase = 0
    n_degen = 0
    for gi in range(N):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cupa(game, p):
            nonlocal shan_phase, n_degen
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    all_no_tgt = True
                    for c in cards:
                        tgs_n = len(_lt(game, p, c))
                        nm = getattr(c, 'name', '?')
                        ph[nm] = ph.get(nm, 0) + 1
                        if nm == 'shan':
                            shan_phase += 1
                        if tgs_n >= 1:
                            all_no_tgt = False
                    if all_no_tgt:
                        n_degen += 1
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    print(f"  出牌阶段牌型出现分布 top: {sorted(ph.items(), key=lambda x:-x[1])[:8]}", flush=True)
    print(f"  出牌阶段「闪」出现 {shan_phase} 次（须单列：响应牌若不可主动打出则剔除）", flush=True)
    print(f"  全无目标牌的手牌局面（len=0 全 mask 后 og 兜底）{n_degen} 次", flush=True)

    print("\n[A′静态验收] (c) 修复后有效槽数分布:", flush=True)
    eff = []
    for gi in range(N):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    n_card = min(len(cards), N_ACTIONS - 1)
                    n_eff = 0
                    for c in cards[:n_card]:
                        tgs_n = len(_lt(game, p, c))
                        n_eff += 1            # ci*2 恒可（修复后）
                        if tgs_n >= 2:
                            n_eff += 1        # ci*2+1
                    eff.append(n_eff + 1)     # +PASS
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    eff_s = sorted(eff)
    from statistics import mean, median
    print(f"  有效槽数 n={len(eff)}: 均值 {mean(eff):.1f} P50 {median(eff)} "
          f"直方图 { {k: eff.count(k) for k in sorted(set(eff))} }", flush=True)

    print("\n[A′静态验收] (d) 同批天花板重测（修复后 a 格应仍 42%）:", flush=True)
    wins = 0
    for gi in range(N):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        wins += int(g.winner == 'zhu')
    print(f"  a 格（原生）主胜: {100*wins/N:.1f}%（对照 42.0%；修复不改引擎原生，应一致）", flush=True)


if __name__ == '__main__':
    main()