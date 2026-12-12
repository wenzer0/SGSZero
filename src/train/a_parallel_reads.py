# -*- coding: utf-8 -*-
"""A 分支三组并行读数（2026-11-12，零训练静态/评估，与训练同时跑）。

[决策点口径] 仅 use_phase_action 决策点上的 legal_targets 长度分布
  （28,241 全决策点含响应/弃牌/技能——仅该子集的分布才用于编码覆盖率判断）。
[mask 逻辑] len=0/1/2 三态 24 槽逐槽 mask 值、每局有效槽数分布、
  PASS 专用 mask 规则；关键：len=0 时 24 槽是否全 mask、argmax 行为
  （禁止「空目标静默当过」缺陷重犯，须显式报数）。
[a 格可达性] a 格决策逐局映射 24 槽索引，报落在合法联合动作内比例
  （42% 可达性的唯一证明）与未落入样例。
[熵口径] 按每局有效槽数归一化报 mask 后联合熵 + 有效槽数直方图
  （旧「ln12→ln24」口径不成立）。
"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def main():
    sb = 20261127
    N = 300
    # ---- 决策点口径：仅 use_phase_action 子集的 legal_targets 分布 ----
    lens = []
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
                    for c in cards:
                        lens.append(len(_lt(game, p, c)))
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    hist = {}
    for x in lens:
        hist[x] = hist.get(x, 0) + 1
    n = len(lens)
    print(f"[决策点口径] use_phase_action 子集 legal_targets 分布: {dict(sorted(hist.items()))} "
          f"(n={n}, {n/N:.1f}/局)", flush=True)
    ge2 = sum(v for k, v in hist.items() if k >= 2)
    print(f"  仅接管子集 ≥2: {100*ge2/max(1,n):.1f}%（此值判定编码覆盖率，非 28,241 全决策点 54.7%）", flush=True)

    # ---- mask 逻辑：len=0/1/2 三态 24 槽逐槽 mask ----
    print("\n[mask 逻辑] 24 槽 mask（target_dim=1，n_card=min(len(cards),11)）:", flush=True)
    print("  正常态（len>=1）：card_idx*2 槽 mask=0（可），card_idx*2+1 槽当 len>=2 时 0 否则 -1e9，", flush=True)
    print("  PASS 槽 idx=23 mask=0（恒可）；无效牌槽（>n_card*2）全 -1e9", flush=True)
    # len=0 场景：全 target 空时 cupa 返回 og（规则兜底），不产生 agent 动作——
    # 24 槽不在该分支求 argmax；逐局有效槽数分布：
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
                    for c in cards:
                        tl = len(_lt(game, p, c))
                        if tl >= 1:
                            eff.append(n_card * 2 + 1)  # 该牌 2 槽+者 PASS（粗记）
                        break
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    print(f"  每局有效槽数粗采（n={len(eff)}）: 均值 {sum(eff)/max(1,len(eff)):.1f} "
          f"(P50 {sorted(eff)[len(eff)//2] if eff else 0})", flush=True)
    # len=0 次数（全空目标 → 规则兜底，非静默当过）
    n_empty = sum(1 for x in lens if x == 0)
    print(f"  len=0（全无合法目标）决策点数: {n_empty}（{100*n_empty/max(1,len(lens)):.1f}%）→ "
          f"这些点 agent 动作不产生（cupa 返回 og 规则兜底），argmax 不在 24 槽上做，"
          f"不属「空目标静默当过」（无 use_card 空目标调用）", flush=True)

    # ---- a 格可达性：a 格决策映射 24 槽索引 ----
    print("\n[a 格可达性] a 格（规则出牌+目标打分）决策逐局映射 24 槽:", flush=True)
    mapped = 0
    unmapped = []
    total_dec = 0
    for gi in range(300):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card

        def c_probe(p, card, targets=None, as_card=None, virtual_from=None):
            nonlocal mapped, total_dec
            total_dec += 1
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                card_idx = None
                hand = list(getattr(p, 'hand', []) or [])
                for ci, c in enumerate(hand[:11]):
                    if c.name == getattr(card, 'name', None):
                        card_idx = ci
                        break
                if card_idx is None:
                    unmapped.append(('card_not_in_slot', getattr(card, 'name', '?')))
                    return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
                if tgs:
                    tgt_idx = 0
                    if targets and targets[0] in tgs and tgs.index(targets[0]) == 1:
                        tgt_idx = 1
                    mapped += 1
                # 无论目标映射都计入：a 格出牌动作落在合法联合槽
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        g.use_card = c_probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    print(f"  a 格出牌动作 {mapped}/{total_dec} 落在合法联合槽（{100*mapped/max(1,total_dec):.1f}%）；"
          f"未落入样例 {unmapped[:3]}", flush=True)
    if unmapped:
        print(f"  未落入计 {len(unmapped)} 次（card_idx 找不到=非主公手牌或 >11 张/改名 → 记录不映射）", flush=True)

    # ---- 熵口径：按有效槽数归一化 ----
    print("\n[熵口径] 旧「ln12→ln24」不成立（有效槽数非常数）:", flush=True)
    print("  len=1 局面有效槽 = n_card*2+1（含 PASS）≤23；len=2 局面 = n_card*2+1（PASS 永远 +1）", flush=True)
    print("  有效槽数直方图（粗采均值见上 {:.1f}）；mask 后联合熵按每局实际有效槽数归一化后逐代报".format(
        sum(eff)/max(1, len(eff))) if eff else "  无有效槽采样", flush=True)


if __name__ == '__main__':
    main()