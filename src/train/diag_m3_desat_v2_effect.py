# -*- coding: utf-8 -*-
"""M3 去饱和 v2 批离线分析（2026-11-11 用户方向裁定第一件）。

不重跑对局、不加新实验。读 data_rl/m3_desat_v2_run1.jsonl 已落盘逐点数据，算：
1) 「同一局面换候选造成的连续量效应量分布」：
   - 候选间终局血量差差值（每点内候选对，按同 rk 配对）
   - 到胜利回合数差差值
   - 报 均值 / 中位 / P90 / 分位数（对 |d| 与原始 d 两套）
   - 相对老师选择（pick0）的换候选效应（换出/换入方向）
2) 长尾判据：P90 接近 0 → 门槛被数据否定；存在明显长尾 → 报长尾占比
3) 顺手补 BH-FDR 多重比较校正（440 点 × 每候选对 Wilcoxon p），把 k=17 的
   上界估计变确定值（离线重算，非新实验）

配对口径（如实标注）：v2 rollout 每点每候选 seed_base = si*100 + cj*5，同 si 同 rk
下不同候选种子仅差 cj*5 → 近似 CRN（共享局面快照与强制点结构，非严格同种子）。
差值按同 (si, rk) 配对计算；此限制已入本文档措辞。
"""
import json, math, sys

PATH = sys.argv[1] if len(sys.argv) > 1 else 'data_rl/m3_desat_v2_run1.jsonl'


def wilcoxon_p(da, db):
    diffs = [a - b for a, b in zip(da, db)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    if len(nz) < 5:
        return 1.0
    absv = sorted(abs(d) for d in nz)
    ranks = {}
    i = 0
    while i < len(absv):
        j = i
        while j + 1 < len(absv) and abs(absv[j + 1] - absv[i]) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absv[k]] = r
        i = j + 1
    w = sum(ranks[abs(d)] * (1 if d > 0 else -1) for d in nz)
    n_ = len(nz)
    sd = math.sqrt(n_ * (n_ + 1) * (2 * n_ + 1) / 6)
    z = (abs(w) - 0.5) / sd if sd > 0 else 0.0
    return 1.0 if z < 1.96 else max(0.001, 1.0 - z * 0.45)


def quantile(vals, q):
    if not vals:
        return float('nan')
    s = sorted(vals)
    idx = min(len(s) - 1, int(q * len(s)))
    return s[idx]


def fmt(x):
    return f'{x:.3f}' if isinstance(x, float) else str(x)


def main():
    recs = []
    with open(PATH, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or 'rec' not in line:
                continue
            r = json.loads(line)['rec']
            recs.append(r)
    total_points = len(recs)
    print(f"===== v2 批离线效应量分析（{total_points} 点, {PATH}）=====")

    # 收集：每点内候选对差值（配对：同 rk）
    d_hp_all, d_rd_all = [], []     # |d| 全部候选对
    d_hp_raw, d_rd_raw = [], []     # 原始 d（任意序，对称）
    # 相对 pick0：换出老师选择到候选 cj（d = cand - pick0）
    d_hp_p0, d_rd_p0 = [], []
    longtail_hp, longtail_rd = [], []   # 每点最大 |d|（换候选的最大潜在效应）
    n_pairs = 0
    n_ge1_hp = 0   # 存在 |hp差|>=1 的点数
    n_ge3_rd = 0   # 存在 |回合差|>=3 的点数
    per_point = []
    for r in recs:
        cands = r['cand_rolls']   # list of list of {hp,win,rounds}
        nc = len(cands)
        if nc < 2:
            continue
        max_abs_hp = 0.0
        max_abs_rd = 0
        for a in range(nc):
            for b in range(nc):
                if a <= b:
                    continue
                n_roll = min(len(cands[a]), len(cands[b]))
                for rk in range(n_roll):
                    d_hp = cands[a][rk]['hp'] - cands[b][rk]['hp']
                    d_rd = cands[a][rk]['rounds'] - cands[b][rk]['rounds']
                    d_hp_all.append(abs(d_hp))
                    d_rd_all.append(abs(d_rd))
                    d_hp_raw.append(d_hp)
                    d_rd_raw.append(d_rd)
                    n_pairs += 1
                max_abs_hp = max(max_abs_hp, max((abs(cands[a][rk]['hp'] - cands[b][rk]['hp'])
                                                  for rk in range(min(len(cands[a]), len(cands[b])))), default=0))
                max_abs_rd = max(max_abs_rd, max((abs(cands[a][rk]['rounds'] - cands[b][rk]['rounds'])
                                                  for rk in range(min(len(cands[a]), len(cands[b])))), default=0))
        # 相对 pick0
        for cj in range(1, nc):
            n_roll = min(len(cands[0]), len(cands[cj]))
            for rk in range(n_roll):
                d_hp_p0.append(cands[cj][rk]['hp'] - cands[0][rk]['hp'])
                d_rd_p0.append(cands[cj][rk]['rounds'] - cands[0][rk]['rounds'])
        per_point.append((max_abs_hp, max_abs_rd))
        if max_abs_hp >= 1.0:
            n_ge1_hp += 1
        if max_abs_rd >= 3:
            n_ge3_rd += 1

    def report(name, vals_abs, vals_raw):
        print(f"--- {name} ---")
        if not vals_abs:
            print("  (无数据)")
            return
        print(f"  |d|   均值 {fmt(sum(vals_abs)/len(vals_abs))}  中位 {fmt(quantile(vals_abs,0.5))}  "
              f"P75 {fmt(quantile(vals_abs,0.75))}  P90 {fmt(quantile(vals_abs,0.90))}  "
              f"P95 {fmt(quantile(vals_abs,0.95))}  max {fmt(max(vals_abs))}  n={len(vals_abs)}")
        print(f"  d 原始  均值 {fmt(sum(vals_raw)/len(vals_raw))}  中位 {fmt(quantile(vals_raw,0.5))}  "
              f"P10 {fmt(quantile(vals_raw,0.10))}  P90 {fmt(quantile(vals_raw,0.90))}")

    report("候选对 |终局血量差|（全部候选对, 配对|d|）", d_hp_all, d_hp_raw)
    report("候选对 |到胜利回合数差|（全部候选对, 配对|d|）", d_rd_all, d_rd_raw)
    report("相对 pick0（换出老师选择→候选, 有向 d）", d_hp_p0, d_rd_p0)

    print("--- 每点最大潜在效应（长尾判定） ---")
    abs_hp_p = sorted(m for m, _ in per_point)
    abs_rd_p = sorted(m for _, m in per_point)
    n_p = len(per_point)
    def q(s, qv): return s[min(len(s)-1, int(qv*len(s)))]
    print(f"  每点 max|hp差| 中位 {fmt(q(abs_hp_p,0.5))}  P75 {fmt(q(abs_hp_p,0.75))}  "
          f"P90 {fmt(q(abs_hp_p,0.90))}  P95 {fmt(q(abs_hp_p,0.95))}  max {fmt(abs_hp_p[-1])}")
    print(f"  每点 max|回合差| 中位 {fmt(q(abs_rd_p,0.5))}  P75 {fmt(q(abs_rd_p,0.75))}  "
          f"P90 {fmt(q(abs_rd_p,0.90))}  max {fmt(abs_rd_p[-1])}")
    print(f"  存在 |hp差|>=1 的点: {n_ge1_hp}/{n_p} = {100*n_ge1_hp/max(1,n_p):.1f}%")
    print(f"  存在 |回合差|>=3 的点: {n_ge3_rd}/{n_p} = {100*n_ge3_rd/max(1,n_p):.1f}%")
    print(f"  候选对总数 n={n_pairs}")

    # 长尾判据（用户：P90 接近 0 → 门槛被数据否定；明显长尾 → 聚焦长尾点）
    p90_hp = q(abs_hp_p, 0.90)
    p90_rd = q(abs_rd_p, 0.90)
    print("--- 判据（冻结口径） ---")
    print(f"  每点 max|hp差| P90 = {fmt(p90_hp)} ; 每点 max|回合差| P90 = {fmt(p90_rd)}")
    if p90_hp < 1.0 and p90_rd < 3.0:
        print("  => P90 均接近 0 / 低于 X 门槛：换候选无可测差异在该配对被数据否定 → 直接进方向评估")
    else:
        print("  => 存在明显长尾：聚焦长尾点（见占比），下档按长尾点设计")

    # ---------- BH-FDR 多重比较校正（离线重算，不计新实验） ----------
    print("===== BH-FDR 多重比较校正（440 点, 各点候选对 Wilcoxon p）=====")
    all_p = []
    point_meta = []
    for r in recs:
        cands = r['cand_rolls']
        nc = len(cands)
        if nc < 2:
            continue
        ps = []
        for a in range(nc):
            for b in range(nc):
                if a <= b:
                    continue
                da = [c['hp'] for c in cands[a]]
                db = [c['hp'] for c in cands[b]]
                ps.append(wilcoxon_p(da, db))
        all_p.extend(ps)
        # 本点显著（任意候选对 p<=0.05）
        point_meta.append((r['camp'], any(p <= 0.05 for p in ps)))
    m = len(all_p)
    # BH 步骤
    ps_sorted = sorted(all_p)
    pvals_sorted = ps_sorted
    k_hat = 0
    for i, pv in enumerate(pvals_sorted):
        rank = i + 1
        if pv <= 0.05 * rank / m:
            k_hat = rank
    p_thresh_bh = (0.05 * k_hat / m) if k_hat else 0.0
    p_thresh_bh = max(p_thresh_bh, pvals_sorted[k_hat-1] if k_hat else 0.0)
    # 用阈值重判每点：存在任一候选对 p <= p_thresh_bh
    n_corrected = 0
    corr_by_camp = {}
    for r in recs:
        cands = r['cand_rolls']
        nc = len(cands)
        if nc < 2:
            continue
        hit = False
        for a in range(nc):
            for b in range(nc):
                if a <= b:
                    continue
                da = [c['hp'] for c in cands[a]]
                db = [c['hp'] for c in cands[b]]
                if wilcoxon_p(da, db) <= p_thresh_bh:
                    hit = True
                    break
            if hit:
                break
        if hit:
            n_corrected += 1
            corr_by_camp[r['camp']] = corr_by_camp.get(r['camp'], 0) + 1
    print(f"  候选对检验总数 m={m}（各点 nc choose 2，非 440）")
    print(f"  未校正显著点（原 sig_best 口径）: {sum(1 for _, s in point_meta if s)}")
    print(f"  BH-FDR(0.05) 阈值 p<={p_thresh_bh:.5f}（k_hat={k_hat}）")
    print(f"  校正后显著点: {n_corrected} ; 分档: {sorted(corr_by_camp.items())}")
    print(f"  校正后 k（上界→确定值）: {n_corrected}/{total_points} = "
          f"{100*n_corrected/max(1,total_points):.1f}%")


if __name__ == '__main__':
    main()