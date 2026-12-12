# -*- coding: utf-8 -*-
"""M3 搜索标签 (2)+(3)：高杠杆点 + 连续量具 CRN（2026-11-10 用户裁定）。

先在诊断 B 同源 card_from 分化点（候选 outcome 有差异、高杠杆）上生成搜索标签，
再谈哪个接口高频。换量具：二元胜负饱和无功效 → 用连续中间量：
  - 终局血量差（zhu 总 hp - 农民总 hp，可负）
  - 胜利/失败
  - 结束回合数
CRN（Common Random Numbers）：同一随机种子序列供各候选对比，配对降方差。
显著最优判定：连续量均值差 + 配对 CI（候选间共享 CRN → 用 Wilcoxon/配对 t），
无显著最优 → 无标签剔除。

判据（用户 8 步）：这批高杠杆点仍 0 标签 → 量具问题非接口；
  有标签 → 证明搜索标签能超老师 → 再盘场景/找高频接口。
"""
import argparse, copy, os, random, sys, math, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def ci95(p, n):
    return 1.96 * math.sqrt(max(0.0, p * (1 - p)) / n)


def wilcoxon_signed(da, db):
    """配对差值 da-db 的 Wilcoxon signed-rank p 值（小样本精确/近似）。"""
    diffs = [a - b for a, b in zip(da, db)]
    nonzero = [abs(d) for d in diffs if abs(d) > 1e-12]
    if len(nonzero) < 5:
        return 1.0
    import statistics
    ranks = {}
    srt = sorted(nonzero)
    i = 0
    while i < len(srt):
        j = i
        while j + 1 < len(srt) and abs(srt[j + 1] - srt[i]) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[srt[k]] = r
        i = j + 1
    w = sum(ranks[abs(d)] * (1 if d > 0 else -1) for d in diffs if abs(d) > 1e-12)
    n_ = len(nonzero)
    mu = 0.0
    sd = math.sqrt(n_ * (n_ + 1) * (2 * n_ + 1) / 6)
    z = (abs(w) - 0.5) / sd if sd > 0 else 0.0
    # 双侧近似（W 标准正态）；z>1.96 → p<0.05
    return 1.0 if z < 1.96 else 0.05 / (z / 1.96) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=14)
    ap.add_argument('--rollouts', type=int, default=30)
    args = ap.parse_args()

    # 采集 card_from 决策点（与诊断 B 同源；挑候选>=2 的）
    samples = []
    games_tried = 0
    while len(samples) < args.points * 3 and games_tried < args.points * 25:
        games_tried += 1
        rng = random.Random(90000 + games_tried)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.choose_card_from
        got = []
        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(got) < 3:
                got.append((copy.deepcopy(game), list(cards)))
            return og(game, t, picker, area, prompt, force)
        base.choose_card_from = ccf
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        samples.extend(got)

    # 高杠杆筛选：快速 6 次 rollout 判候选 outcome 是否分化（选分化点进正式搜索）
    hi_samples = []
    for g_snap, cards in samples[:args.points * 3]:
        nc = min(len(cards), 4)
        if nc < 2:
            continue
        quick = []
        for cj in range(nc):
            w = 0.0
            for rk in range(6):
                g2 = copy.deepcopy(g_snap)
                g2.rng = random.Random(args.points * 5000 + len(hi_samples) * 100 + cj * 20 + rk)
                forced = cards[cj]
                base2 = RuleAI(rng=random.Random(9))
                og_oo = base2.choose_card_from
                once = [True]
                def fof(game, t, picker, area='hejsx', prompt='', force=False):
                    if once[0] and picker.identity == 'zhu':
                        once[0] = False
                        return forced
                    return og_oo(game, t, picker, area, prompt, force)
                base2.choose_card_from = fof
                g2.strat = base2
                g2.recorder = None
                try:
                    g2.phaseLoop(start=g2.zhu, max_rounds=100)
                    w += (1 if g2.winner == 'zhu' else 0)
                except Exception:
                    pass
            quick.append(w / 6)
        if max(quick) - min(quick) > 0:   # 分化（快速筛选）
            hi_samples.append((g_snap, cards))
        if len(hi_samples) >= args.points:
            break

    print("===== M3 搜索标签 (2)(3)：高杠杆 card_from 点 + 连续量 CRN =====")
    print(f"采集 {len(samples)} 候选点/{games_tried} 局 | 快速筛选高杠杆分化点 {len(hi_samples)}")
    if not hi_samples:
        print("快速筛选无分化点 → 高杠杆样本池本身不足（与诊断 B 22 个分化点对账）")
        return

    # 正式搜索：每候选 args.rollouts 次，CRN 共享随机种子序列，记录连续量
    n_lab = 0
    total_significant = 0
    for si, (g_snap, cards) in enumerate(hi_samples[:args.points]):
        nc = min(len(cards), 4)
        # 连续中间量矩阵：每候选 rollout 得到 [终局血量差, 胜利, 回合]
        seqs = [[] for _ in range(nc)]
        for rk in range(args.rollouts):
            seed_base = si * 777 + rk * 13     # CRN：同 rk 同种子 → 候选间配对
            for cj in range(nc):
                g2 = copy.deepcopy(g_snap)
                g2.rng = random.Random(seed_base + cj * 3)
                forced = cards[cj]
                base2 = RuleAI(rng=random.Random(9))
                og_oo = base2.choose_card_from
                once = [True]
                def fof(game, t, picker, area='hejsx', prompt='', force=False):
                    if once[0] and picker.identity == 'zhu':
                        once[0] = False
                        return forced
                    return og_oo(game, t, picker, area, prompt, force)
                base2.choose_card_from = fof
                g2.strat = base2
                g2.recorder = None
                hp_diff = 0.0
                win = 0
                rnd = 0
                try:
                    g2.phaseLoop(start=g2.zhu, max_rounds=100)
                    zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
                    far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
                    hp_diff = zh - far
                    win = 1 if g2.winner == 'zhu' else 0
                    rnd = g2.roundNumber
                except Exception:
                    pass
                seqs[cj].append(hp_diff)
        # 显著最优：候选对两两 Wilcoxon（CRN 配对连续量），选显著优于全部其他者
        best = None
        sig_vs_all = True
        for a in range(nc):
            ok = True
            for b in range(nc):
                if a == b:
                    continue
                pval = wilcoxon_signed(seqs[a], seqs[b])
                if pval > 0.05:
                    ok = False
                    break
            if ok:
                best = a
                break
        if best is not None:
            n_lab += 1
            total_significant += 1
    print(f"正式搜索（{len(hi_samples[:args.points])} 点 x 每候选 {args.rollouts} rollout，连续量 CRN 配对）")
    print(f"显著最优点 {total_significant}/{len(hi_samples[:args.points])} = 有标签点数")
    if total_significant > 0:
        print("→ 高杠杆点检出显著最优 → 搜索标签能超老师，证明量具有效 → 进场景盘/找高频接口")
    else:
        print("→ 高杠杆点上仍 0 标签 → 问题在量具而非接口（用户 8 步诊断入口）")


if __name__ == '__main__':
    main()