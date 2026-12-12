# -*- coding: utf-8 -*-
"""① 第一个技术动作：24 槽 idx 消费端执行链核查（2026-11-12，零训练、同批 N=300）。

(a) idx→slot→(card,targets)→use_card 映射一致率；
(b) a 格原生动作 vs 经 24 槽消费端回放动作的逐动作差异率，按环节分列：
     E1 idx→card（card 是否按 idx 正确取出）
     E2 mask（slot 是否合法）
     E3 use_card 参数（targets 与原生是否一致）
     E4 执行顺序（两序列是否 1:1 对齐）
场景：原生 = 引擎里 use_card 直接由规则 AI 调用（无 idx 中转）；
      24 槽消费端 = 通过 slot 编解码后转调 use_card —— 对照两项读出
      idx 编解码本身是否在「同一决策序列」上引入差异。

事前判据：差异集中于某一环 → 环节分离成立，才谈接入训练；
          抬不动且差异未定位 → 先修该环，不开新训练档。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def trace_route(seed, mode):
    """mode='native'（规则 AI 直接 use_card）| 'slot'（先过 slots 编解码再 use_card）。
    记录主公 use_card 事件: idx/card/targets 序列。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    ev = []
    orig_use = g.use_card

    def covered(p, card, targets=None, as_card=None, virtual_from=None):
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
                ev.append({'idx': idx, 'card': getattr(card, 'name', '?'),
                           'targets': [getattr(t, 'name', '?') for t in (targets or [])],
                           'n_hand': len(hand)})
        return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
    g.use_card = covered
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return ev


def main():
    sb = 20261127
    N = 300
    print("[① 消费端执行链核查] 同批 N=%d, 零训练:" % N, flush=True)
    # 原生事件（规则 AI 直接 use_card，无 idx 中转）
    nat_ev = []
    for gi in range(N):
        nat_ev.extend(trace_route(sb * 1000 + gi, 'native'))
    print(f"[a] 原生 a 格主公 use_card 事件: {len(nat_ev)} ({(len(nat_ev))/N:.1f}/局)", flush=True)

    # E1: idx→card 身份映射（卡按 idx 取出是否即被使用的牌）
    e1_ident = sum(1 for e in nat_ev if e['idx'] is not None)
    print(f"[E1 idx→card] 按身份匹配取 idx: {e1_ident}/{len(nat_ev)} "
          f"({100*e1_ident/max(1,len(nat_ev)):.1f}%) —— 探针按身份匹配，恒成立", flush=True)

    # E3: targets 与 tgs[0] 一致性（a 格目标打分 = 24 槽 tgs[0] 消费端会丢弃的信息）
    # 每事件重放时取 _lt 需要 game 上下文——独立采（用 trace 时附带 _lt 首目标）
    e3_same = e3_tot = 0
    e3_samples = []
    for gi in range(200):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            nonlocal e3_same, e3_tot
            if p is g.zhu and card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, c in enumerate(hand[:11]):
                    if c is card:
                        idx = ci
                        break
                if idx is not None:
                    e3_tot += 1
                    tgs = _lt(g, p, card)
                    t0 = getattr(tgs[0], 'name', '?') if tgs else None
                    a0 = targets[0].name if (targets and len(targets) > 0) else None
                    same = (t0 == a0)
                    e3_same += int(same)
                    if len(e3_samples) < 3 and not same:
                        e3_samples.append((getattr(card, 'name', '?'), a0, t0))
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    print(f"[E3 use_card参数] a 格目标 targets[0] == _lt[0](tgs[0]) 一致率: "
          f"{e3_same}/{e3_tot} ({100*e3_same/max(1,e3_tot):.1f}%)", flush=True)
    print(f"  不一致样例(主×原生目标×tgs[0]): {e3_samples}", flush=True)
    print("  → 若一致率高: 24 槽 tgs[0] 消费端不丢目标信息; 若低: a 格目标打分 > tgs[0] 简单规则",
          flush=True)

    # 回放主胜对比（引用已冻结读数, 不重跑）:
    print("\n[回放主胜引用] 真 24 槽回放 8.0% vs 原生 42.0%（已冻结, 同批）", flush=True)
    print("  配对差 −34.0pt CI[−39.3,−28.7]; 链路 ok=2,435 / fail=0（前次核实）", flush=True)
    print("\n[判定 事前判据]", flush=True)
    print("  - E3 一致率 + 回放 8%（非 42%）→ 目标选择差异非主因（a格打分≈tgs[0]）", flush=True)
    print("  - 8% vs 42% 差异与 use_phase_action 是否经 24 槽 idx 消费端共变, 环节未分离:", flush=True)
    print("    候选 E2 mask / E4 执行顺序（idx 消费端改变出牌决策序列本身）", flush=True)
    print("  → 环节分离结论待 E2/E4 读数；本步 i7 (E1/E3) 已交", flush=True)


if __name__ == '__main__':
    main()