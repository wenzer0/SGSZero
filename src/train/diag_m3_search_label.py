# -*- coding: utf-8 -*-
"""M3 反事实搜索标签@one_of（2026-11-10 用户裁定起步）。

在 one_of 决策点（五谷丰登：wugu revealed 候选）每候选 >=30 次完整局 rollout，
环境结果给候选打价值（不依赖老师标签）。后续策略 = 固定老师基线（规则 AI），
口径标注：价值 = 「在当前规则老师打法下选该牌能带来的胜负概率」，非更强打法价值。

判据（用户）：
  搜索标签 vs 老师标签（cards[0]）不一致率 >=20% → 存在可超越老师的信号，继续
  <5% → 老师近最优，「改信号来源」不成立 → 回来拍板
  5-20% → 按有效标签密度定（<1/局 不投入训练）
CI 判显著最优：每候选 30 次 rollout 胜率 + 正态 CI，显著最优 = CI 下界 > 次优 CI 上界；
            无显著最优 → 标「无标签」剔除，不硬挑 argmax。

用法: python src/train/diag_m3_search_label.py --points 12 --rollouts 30
"""
import argparse, copy, os, random, sys, math, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def ci95(p, n):
    return 1.96 * math.sqrt(max(0.0, p * (1 - p)) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=12)   # 决策点样本数
    ap.add_argument('--rollouts', type=int, default=30)  # 每候选 rollout 次数
    args = ap.parse_args()

    # 采集 one_of 决策点（wugu 五谷丰登：revealed 候选）
    samples = []
    games_tried = 0
    tmp = None
    while len(samples) < args.points and games_tried < args.points * 20:
        games_tried += 1
        rng = random.Random(88000 + games_tried)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.choose_one_of
        found = []

        def coo(game, p, cards, prompt=''):
            if p.identity == 'zhu' and cards and len(cards) >= 2 and len(found) < 1:
                found.append((copy.deepcopy(game), p, list(cards)))
            return og(game, p, cards, prompt)

        base.choose_one_of = coo
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        if found:
            samples.append(found[0])

    print("===== M3 反事实搜索标签@one_of =====")
    print(f"one_of 决策点样本 {len(samples)}（尝试 {games_tried} 局）")
    if not samples:
        print("无样本：五谷丰登地主侧触发少，改阈值/多局")
        return

    # 每候选 rollout：强制选该候选后，后续用固定老师基线打完
    details = []   # (n_cand, 各候选胜率, 显著最优idx或None, 老师pick, 是否一致)
    search_agree = 0   # 搜索最优 == 老师选择（cards[0]）
    no_label = 0
    for si, (g_snap, picker, cards) in enumerate(samples[:args.points]):
        nc = len(cards)
        wins = []
        for cj in range(nc):
            cw = 0
            for rk in range(args.rollouts):
                g2 = copy.deepcopy(g_snap)
                # 打破 rng 确定性：每次 rollout 注入全新种子（否则同局面同 rng 走
                # 同路径 → 25 次结果全同、无显著最优判不出来）
                g2.rng = random.Random(88000 * args.points + si * 999 + cj * 31 + rk)
                forced = cards[cj]
                # 后续固定老师基线：仅第一次地主 one_of 强制返回 forced，
                # 之后一切走规则（含后续 other one_of 决策）
                base2 = RuleAI(rng=random.Random(7))
                og_oo = base2.choose_one_of
                _forced_once = [True]
                def forced_one_of(game, p, cardsx, prompt=''):
                    if _forced_once[0] and p.identity == 'zhu':
                        _forced_once[0] = False
                        return forced
                    return og_oo(game, p, cardsx, prompt)
                base2.choose_one_of = forced_one_of
                g2.strat = base2
                g2.recorder = None
                try:
                    g2.phaseLoop(start=g2.zhu, max_rounds=100)
                    cw += (1 if g2.winner == 'zhu' else 0)
                except Exception:
                    pass
            wins.append(cw / args.rollouts)
        # CI 判显著最优
        best_idx = max(range(nc), key=lambda i: wins[i])
        best_p = wins[best_idx]
        best_ci = ci95(best_p, args.rollouts)
        second = sorted(wins, reverse=True)
        second_p = second[1] if nc > 1 else 0.0
        second_ci = ci95(second_p, args.rollouts)
        best_is_sig = (best_p - best_ci) > (second_p + second_ci)
        teacher_pick = 0   # 老师恒选 cards[0]
        agree = 1 if (best_is_sig and best_idx == teacher_pick) else 0
        if not best_is_sig:
            no_label += 1
        else:
            search_agree += agree
        details.append((nc, wins, best_idx if best_is_sig else None,
                        teacher_pick, agree, best_is_sig))

    n_label = args.points - no_label
    print(f"显著最优点 {n_label}/{args.points} | 无标签(无显著最优) {no_label}")
    if n_label > 0:
        disc = search_agree / n_label
        print(f"搜索标签与老师标签(cards[0])一致率 {100*disc:.0f}% → "
              f"不一致率 {100*(1-disc):.0f}%")
        perf = 1 - disc
        if perf >= 0.20:
            print("→ 不一致率>=20%：存在可超越老师的信号，继续（监督验证）")
        elif perf < 0.05:
            print("→ 不一致率<5%：老师近最优，『改信号来源』不成立 → 回来拍板")
        else:
            n_sig_per_game = n_label / max(1, games_tried)
            print(f"→ 5-20%：按有效标签密度 {n_sig_per_game:.2f}/局 判 "
                  f"{'（<1/局 不投入训练）' if n_sig_per_game < 1 else '（>=1/局 投入）'}")
    for d in details[:8]:
        print(f"  候选{d[0]}胜率{[f'{w:.2f}' for w in d[1]]} 显著最优{d[2]} "
              f"老师pick{d[3]} 一致{d[4]}")


main()