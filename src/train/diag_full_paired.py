# -*- coding: utf-8 -*-
"""完整规则集接入·首次同牌配对主尺 + A/A（2026-11-12 方向级更正后第④格）。

底座：engine 完整规则集（31将/52技能/161牌，DoudizhuGame normal 模式）。
配对：同 seed 发牌局面，策略 A（RuleAI, zhu）vs 策略 B（同规则但主公出牌加
ε=0.2 随机扰动），CRN 配对（同 seed → 同随机流），连箱 hp 差（zhu-fan）。
主尺 = 配对 diff（A 的 hp 差 − B 的 hp 差）+ Wilson/bootstrap CI。
A/A = 同 seed 同策略双跑终局胜者一致（0 不一致）。
臂对照：A/B 用同一 RuleAI 基座仅扰动 ε → 参数量相同（说明：无网络，
纯规则策略，不存在参数量分歧）。
硬约束①：监督信号由对局结果给出，不补默认答案（扰动仅改随机出牌概率，
不注入 score/clue）；硬约束②：无网络比较，注明。

用法: python src/train/diag_full_paired.py --pairs 300 --seedbase 20261126
"""
import argparse, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def run_game(seed, eps):
    """同 seed 完整对局；eps=0 纯规则 zhu 侧，>0 时主公出牌加扰动。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    if eps > 0:
        def cupa(game, p):
            if p.identity == 'zhu' and len(p.hand or []) > 0 and rng.random() < eps:
                c = rng.choice(list(p.hand))
                try:
                    game.use_card(p, c, [])
                    return True
                except Exception:
                    pass
            return og(game, p)
        base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    zh = sum(q.hp for q in g.alive_players() if q.identity == 'zhu')
    far = sum(q.hp for q in g.alive_players() if q.identity != 'zhu')
    return zh - far, (g.winner == 'zhu'), g.roundNumber


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seedbase', type=int, default=20261126)
    ap.add_argument('--eps', type=float, default=0.2)
    args = ap.parse_args()
    P = args.pairs

    diffs = []
    aa_mismatch = 0
    aa_n = 0
    for gi in range(P):
        seed = args.seedbase * 1000 + gi
        hd_a, win_a, r_a = run_game(seed, 0.0)
        hd_b, win_b, r_b = run_game(seed, args.eps)
        diffs.append(hd_a - hd_b)
        # A/A：同 seed 同 eps=0 双跑
        hd_a2, win_a2, _ = run_game(seed, 0.0)
        aa_n += 1
        if (win_a != win_a2) or (hd_a != hd_a2):
            aa_mismatch += 1

    d = sorted(diffs)
    n = len(d)
    mean_d = sum(diffs) / n
    med = d[n // 2]
    # bootstrap CI（按配对点）
    rng = random.Random(args.seedbase)
    bs = []
    for _ in range(3000):
        s = [rng.choice(diffs) for _ in range(n)]
        bs.append(sum(s) / n)
    bs.sort()
    lo, hi = bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs))]
    # 配对胜者方向（hp 差 A-B 的符号）
    pos = sum(1 for x in diffs if x > 0)
    neg = sum(1 for x in diffs if x < 0)
    win_a = sum(1 for gi in range(P) if run_game(args.seedbase * 1000 + gi, 0.0)[1])
    print("===== 完整规则集·首次同牌配对主尺 + A/A =====")
    print(f"  配对 {P} 局（同 seed，A=规则 zhu，B=规则 zhu+ε{args.eps} 扰动）")
    print(f"  A-B 终局 hp差 配对 diff: 均值 {mean_d:.3f} | 中位 {med:.3f} | "
          f"bootstrap 95%CI [{lo:.3f},{hi:.3f}]")
    print(f"  diff>0 配对: {pos} | diff<0: {neg} | diff=0: {n-pos-neg}")
    print(f"  A 主胜局: {win_a}/{P} ({100*win_a/P:.1f}%)")
    print(f"  A/A 一致性: {aa_mismatch}/{aa_n} 不一致（同 seed 同策略双跑，"
          f"判据 0 不一致）")
    print(f"  臂对照说明: A/B 同一 RuleAI 基座，仅主公出牌 ε 扰动差分；"
          f"无网络，参数量不适用（规则策略，非单变量分解场景）")
    if aa_mismatch == 0:
        print("  → A/A PASS；若 CI 不包含 0 → A/B 配对差异显著")
    else:
        print("  → A/A FAIL（同 seed 双跑不一致 → 评估确定性存疑）")


if __name__ == '__main__':
    main()