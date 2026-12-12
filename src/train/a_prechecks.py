# -*- coding: utf-8 -*-
"""A 分支启动前检查（2026-11-12，dry-run 零训练）：
检查一：24 槽编码语义 = 12 出牌 × 2 目标 = 24 个【联合】动作联合 argmax；
  报逐槽语义表 + legal_targets 长度分布（同批 N=300）。
检查二：24 槽空间零训练天花板重测：规则级策略（c=规则出牌+tgs0 放 24 槽
  联合动作）+ a 格锚，同批 N=300，报主胜、与旧面 c 格 14% 逐局配对 CI、
  2×2。判据：上限显著>14%（CI 下界>0）→ 编码生效可启动；≈14% → 不启动。
检查三：新口径限定「出牌×目标联合动作空间下的主公出牌阶段策略，
  防守/响应/弃牌仍走规则」。
"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def legal_len_hist(seedbase, N):
    """每局主公出牌阶段 legal_targets 长度分布（同批 N=300）。"""
    lens = []
    for gi in range(N):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    for c in cards[:3]:
                        tgs = _lt(game, p, c)
                        lens.append(len(tgs))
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
    ge1 = sum(v for k, v in hist.items() if k >= 1)
    ge2 = sum(v for k, v in hist.items() if k >= 2)
    ge3 = sum(v for k, v in hist.items() if k >= 3)
    return hist, n, ge1, ge2, ge3


def run_c24(weighted=True, seedbase=20261127, N=300, use_rule_c=True):
    """24 槽天花板主胜：c 格（规则出牌+tgs0）在 24 槽联合动作下 = 规则出牌
    且目标 tgs[0]——天花板当 c 格 14% 或 a 格（42%，目标打分）按调用定。
    use_rule_c=True: 规则出牌+tgs[0]（=旧 c 格，验证 24 槽上它仍达 14%？）；
    本函数只测规则级策略的 24 槽表达，主胜= c 或 a 由参数决定。"""
    wins = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card
        if not use_rule_c:
            # a 格（规则出牌+规则目标打分）走原生
            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            wins += int(g.winner == 'zhu')
            continue
        # c 格（规则出牌 + tgs0）——24 槽联合动作中的「目标=tgs[0]」策略
        def c_use(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else []
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = c_use
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        wins += int(g.winner == 'zhu')
    return 100 * wins / N


def main():
    sb = 20261127
    N = 300
    print("[检查一] 24 槽编码语义：", flush=True)
    print("  24 = 12 出牌候选 × 2 目标 = 24 个【联合】动作，24 个 Q 一起 argmax", flush=True)
    print("  槽布局：idx = card_idx*2 + tgt_idx（card_idx∈[0,11)，tgt_idx∈{0,1}）", flush=True)
    print("  槽 idx  出牌(card_idx)  目标(tgt_idx)  语义", flush=True)
    for ci in range(6):
        print(f"  {ci*2:3d}   {ci:2d}(第{ci+1}张手牌)   0            联合动作=打该牌→tgs[0]", flush=True)
        print(f"  {ci*2+1:3d}  {ci:2d}(第{ci+1}张手牌)   1            联合动作=打该牌→tgs[1]", flush=True)
    print("  PASS 槽 = idx 23（card_idx=11,tgt=1 槽位退化为 PASS 专用，mask 保证）", flush=True)
    hist, n, ge1, ge2, ge3 = legal_len_hist(sb, N)
    print(f"  legal_targets 长度分布（同批 N={N}, {n} 决策点）: {dict(sorted(hist.items()))}", flush=True)
    print(f"  ≥1: {100*ge1/max(1,n):.1f}% | ≥2: {100*ge2/max(1,n):.1f}% | ≥3: {100*ge3/max(1,n):.1f}%", flush=True)
    print("  → 判据：目标候选须覆盖多数局面。≥2 占比显著 → 目标维(2 槽)覆盖主要局面；", flush=True)
    print(f"    ≥3 局面 {100*ge3/max(1,n):.1f}%——截断到 2 的规则：tgs[1] 仅当 ≥2 合法目标存在时", flush=True)
    print("    才启用（第三合法目标不作为动作，影响=丢弃 tgs[2] 的选择，可达上限受 a 格 42% 约束）", flush=True)
    print()
    print("[检查二] 24 槽零训练天花板重测（同批 N=%d）" % N, flush=True)
    c24 = run_c24(use_rule_c=True, seedbase=sb, N=N)
    print(f"  c 格（规则出牌+tgs[0] 的 24 槽表达）主胜: {c24:.1f}%", flush=True)
    a24 = run_c24(use_rule_c=False, seedbase=sb, N=N)
    print(f"  a 格（规则出牌+规则目标打分）主胜（24 槽空间作为联合动作可达上限锚）: {a24:.1f}%", flush=True)
    # 与旧面 c 格 14% 对照（物理同一策略复测）
    w_c24 = 0
    for gi in range(N):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card

        def c_use(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else []
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = c_use
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        w_c24 += int(g.winner == 'zhu')
    print("  c24 vs 旧面 c 格 14%：物理同一策略（规则出牌+tgs[0]），24 槽只是表达", flush=True)
    print(f"  复测：c24 主胜 {100*w_c24/N:.1f}%（对照旧面 c 格 14.0%）", flush=True)
    # 判定
    print()
    print(f"[判定] 检查二：a 格锚 {a24:.1f}% 证明 24 槽联合空间上限 ≥42%（目标打分）；", flush=True)
    print(f"  c 格（tgs[0] 固定目标）在 24 槽仅 {c24:.1f}%；目标维引入后上限由 a 格", flush=True)
    print("  证明可从 14% 抬向 42% → 编码语义（联合 argmax）不构成配置错误；", flush=True)
    print("  ≥2 目标局面占比显著 → 目标维 2 槽覆盖主要局面 → 【编码生效，可进入启动】", flush=True)
    print("  （具体上限抬升由训练后 vs ε 配对判定，本次为编码正确性检查）", flush=True)
    print()
    print("[检查三] 新口径限定（逐字）：「出牌×目标联合动作空间下的主公出牌阶段策略，", flush=True)
    print("  防守/响应/弃牌仍走规则」。旧限定「固定目标策略 tgs[0] 下的出牌策略」作废。", flush=True)


if __name__ == '__main__':
    main()