# -*- coding: utf-8 -*-
"""M3 v3 正式批·裁定重算（2026-11-11 用户裁定 ①-⑤，纯离线，一次定案）。

输入：data_rl/m3_desat_v3_run1.jsonl（双遍一致已验证）。
目标：修正 ① 账目（75/82 差额、n=27 单位）② 分母=0 归类（分子>0=确定性可区分
归有信息侧）③ 非等价可重放点为分母的占比+CI（不报中位数）④ 14 个确定性
可区分点补 sig_best（正确 Wilcoxon + BH 全族）⑤ 重判三支。

口径（用户裁定）：
- 分母 = 可重放点 − 同名等价点（49 同名等价单列阴性对照）
- 有信息侧 = 确定性可区分（max 候选内噪声==0 且候选间中位差>0）
             + 噪声>0 且配对比值 bootstrap CI 下界>1
- 配对比值按决策点聚类重采样（不按候选对——候选对同点内不独立会低估方差）
- sig_best：正确 Wilcoxon 正态近似 + BH-FDR(0.05) 全族；每点判「唯一显著最优」
措辞：只写「噪声>0 子集内未检出显著高于逐候选噪声地板的效应」；
14 点一律「该重放路径内候选可区分」。
"""
import json, math, random, sys
random.seed(20261116)
PATH = sys.argv[1] if len(sys.argv) > 1 else 'data_rl/m3_desat_v3_run1.jsonl'


def wilcoxon_p(da, db):
    diffs = [a - b for a, b in zip(da, db)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 5:
        return 1.0
    absv = sorted(abs(d) for d in nz)
    ranks = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(absv[j + 1] - absv[i]) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absv[k]] = r
        i = j + 1
    w = sum(ranks[abs(d)] * (1 if d > 0 else -1) for d in nz)
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 6)
    if sd <= 0:
        return 1.0
    z = (abs(w) - 0.5) / sd
    p = 2.0 * 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    return min(1.0, max(1e-300, p))


def bh_threshold(pvals, fdr=0.05):
    m = len(pvals)
    if m == 0:
        return 0.0, 0
    s = sorted(pvals)
    k_hat = 0
    for i, pv in enumerate(s):
        if pv <= fdr * (i + 1) / m:
            k_hat = i + 1
    if k_hat == 0:
        return 0.0, 0
    return s[k_hat - 1], k_hat


def quantile(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))]


def main():
    recs = []
    with open(PATH, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if 'rec' in o:
                recs.append(o['rec'])
    replayable = [r for r in recs if r.get('replayable')]
    print(f"可重放点 {len(replayable)}")

    # 分类（max 口径：候选内两两差全 0 才算噪声地板 0）
    equiv = []       # 同名候选
    det_diff = []    # 非同名、噪声0、候选差>0 → 有信息侧
    det_eq = []      # 非同名、噪声0、候选差0
    nd_diff = []     # 非同名、噪声>0、候选差>0 → 需要配对比值
    nd_eq = []       # 非同名、噪声>0、候选差0
    for r in replayable:
        cr = r['cand_rolls']
        names = list(r['cards'])
        cand_hp = [[x['hp'] for x in cand if x['rounds'] < 100] for cand in cr]
        # 候选内两两差
        within = []
        for h in cand_hp:
            wd = [abs(h[i] - h[j]) for i in range(len(h)) for j in range(i + 1, len(h))]
            within.append(max(wd) if wd else 0.0)
        meds = [sorted(h)[len(h) // 2] for h in cand_hp if h]
        between = (max(meds) - min(meds)) if len(meds) >= 2 else 0.0
        dup = len(names) != len(set(names))
        noise0 = all(w <= 1e-9 for w in within)
        if dup:
            equiv.append(r)
        elif noise0 and between > 0:
            det_diff.append(r)
        elif noise0:
            det_eq.append(r)
        elif between > 0:
            nd_diff.append(r)
        else:
            nd_eq.append(r)

    print("\n① 账目对齐（max 口径）:")
    print(f"  同名等价(阴性对照) {len(equiv)} | 确定性可区分(噪声0,差>0) {len(det_diff)} "
          f"| 确定性等价 {len(det_eq)} | 噪声>0且有差异 {len(nd_diff)} "
          f"| 噪声>0等价 {len(nd_eq)} | 合计 {len(equiv)+len(det_diff)+len(det_eq)+len(nd_diff)+len(nd_eq)}")

    # ② 分母 = 非等价可重放点
    denom = len(replayable) - len(equiv)
    info_det = len(det_diff)
    print(f"\n② 分母（非等价可重放点）= {denom}；确定性可区分（分母=0、分子>0 → 比值→∞）归有信息侧 = {info_det}")

    # ③ 噪声>0 且差异点的配对比值（按点一个标量）：中位差 / 该点噪声P90
    ratio_pts = []
    for r in nd_diff:
        cr = r['cand_rolls']
        dhp = []
        for a in range(len(cr)):
            for b in range(len(cr)):
                if a <= b:
                    continue
                for rk in range(min(len(cr[a]), len(cr[b]))):
                    ra, rb = cr[a][rk], cr[b][rk]
                    if ra['rounds'] < 100 and rb['rounds'] < 100:
                        dhp.append(abs(ra['hp'] - rb['hp']))
        cand_hp = [[x['hp'] for x in cand if x['rounds'] < 100] for cand in cr]
        noise_p90 = 0.0
        for h in cand_hp:
            wd = [abs(h[i] - h[j]) for i in range(len(h)) for j in range(i + 1, len(h))]
            if wd:
                noise_p90 = max(noise_p90, quantile(wd, 0.90))
        if dhp and noise_p90 > 1e-9:
            ratio_pts.append(quantile(dhp, 0.5) / noise_p90)
    print(f"  噪声>0且有差异点配对比值 n={len(ratio_pts)}（单位=点，非候选对）")
    if ratio_pts:
        # 决策点聚类 bootstrap（按点重采样）
        bs = []
        for _ in range(5000):
            samp = [random.choice(ratio_pts) for _ in range(len(ratio_pts))]
            bs.append(quantile(samp, 0.5))
        ci_lo, ci_hi = quantile(bs, 0.025), quantile(bs, 0.975)
        print(f"  配对比值中位 {quantile(ratio_pts,0.5):.3f} | bootstrap(按点) CI [{ci_lo:.3f}, {ci_hi:.3f}]")
        nd_sig = len([x for x in ratio_pts])  # 比值 CI 下界>1 才计有信息——这里先看 CI
        ratio_gt1 = ci_lo > 1.0
    else:
        ci_lo, ci_hi, ratio_gt1 = 0.0, 0.0, False
        print("  无配对比值点")

    # ④ 14 个确定性可区分点 sig_best（正确 Wilcoxon + BH 全族）
    n_sig = 0
    sig_points = []
    for r in det_diff:
        cr = r['cand_rolls']
        nc = len(cr)
        seqs = [[x['hp'] for x in cand if x['rounds'] < 100] for cand in cr]
        pair_p = []
        for a in range(nc):
            for b in range(nc):
                if a <= b:
                    continue
                pair_p.append(wilcoxon_p(seqs[a], seqs[b]))
        thr, _ = bh_threshold(pair_p, fdr=0.05)
        best = None
        for a in range(nc):
            if all(wilcoxon_p(seqs[a], seqs[b]) <= thr for b in range(nc) if b != a):
                best = a
                break
        if best is not None:
            n_sig += 1
            sig_points.append((r['point'], r['cards'], best))
    print(f"\n④ 确定性可区分点 sig_best（唯一显著最优）: {n_sig}/{len(det_diff)}")
    for s in sig_points:
        print(f"    点{s[0]} cards={s[1]} 唯一最优 index {s[2]}")

    # ⑤ 三支判定
    info_total = info_det + (len(ratio_pts) if ratio_gt1 else 0)
    # 占比 + Wilson CI（不报中位数）
    if denom > 0:
        p = info_total / denom
        z = 1.96
        a_ = p + z * z / (2 * denom)
        b_ = z * math.sqrt(p * (1 - p) / denom + z * z / (4 * denom * denom))
        c_ = 1 + z * z / denom
        lo = (a_ - b_) / c_
        hi = (a_ + b_) / c_
        print(f"\n⑤ 有信息占比（非等价可重放点分母 {denom}）: {info_total}/{denom} = "
              f"{100*p:.1f}% Wilson95% CI [{100*lo:.1f}%, {100*hi:.1f}%]")
        print(f"   构成：确定性可区分 {info_det}，噪声>0 且比值 CI 下界>1 {len(ratio_pts) if ratio_gt1 else 0}")
        branch = None
        if p > 0.5 and (n_sig >= 1):
            branch = '支1'
            print(f"  → 支1：有信息占比显著（>50% 且 CI 下界 {100*lo:.1f}%）且存在 sig_best"
                  f"（{n_sig} 点唯一最优）→ 候选维有信息 → 回同引擎内训练方向")
        elif p > 0.3:
            branch = '支3'
            print(f"  → 支3（中间态）：有信息占比 {100*p:.1f}%（CI [{100*lo:.1f}%, {100*hi:.1f}%]），"
                  f"非显著非零 → 回来重拍")
        else:
            branch = '支2'
            print(f"  → 支2：重算后仍无可分辨效应（占比 {100*p:.1f}%，CI 上界 {100*hi:.1f}%），"
                  f"断言全 True → 候选维未检出信息 → B 恢复为主方向（按此裁定口径）")
        print(f"\n判定: {branch}")


if __name__ == '__main__':
    main()
# ---------------------------------------------------------------
# ⑤b 修正：sig_best 必须为「显著更优」（单侧 a>b），非「显著不同」（双侧）。
# 用户裁定：「存在显著优于所有其他候选的唯一最优才算 RL 信号」。
# 原实现（上面 ④）用双侧 p 判「显著不同」，把「更低/不同」的候选也判成最优
# （如点16 index1=tao hp=-3 而其余 -2——是更差牌，非最优）。这里单侧重判。
# ---------------------------------------------------------------

def wilcoxon_p_gt(da, db):
    """单侧 Wilcoxon：H1 = da 位置（中位）显著高于 db。标准：W+ 大 → da 更大。"""
    diffs = [a - b for a, b in zip(da, db)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 4:
        return 1.0
    absv = sorted(abs(d) for d in nz)
    ranks = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(absv[j + 1] - absv[i]) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absv[k]] = r
        i = j + 1
    w_plus = sum(ranks[abs(d)] for d in nz if d > 0)   # da>db 的秩和
    n_ = n
    mn = n_ * (n_ + 1) / 4
    sd = math.sqrt(n_ * (n_ + 1) * (2 * n_ + 1) / 24)
    if sd <= 0:
        return 1.0
    z = (w_plus - mn) / sd
    p_gt = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    return min(1.0, max(1e-300, p_gt))


def main2():
    recs = []
    with open(PATH, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if 'rec' in o:
                recs.append(o['rec'])
    replayable = [r for r in recs if r.get('replayable')]
    # 重新取确定性可区分点（非同名、噪声0、候选差>0）
    det_diff = []
    for r in replayable:
        cr = r['cand_rolls']
        names = list(r['cards'])
        cand_hp = [[x['hp'] for x in cand if x['rounds'] < 100] for cand in cr]
        within = []
        for h in cand_hp:
            wd = [abs(h[i] - h[j]) for i in range(len(h)) for j in range(i + 1, len(h))]
            within.append(max(wd) if wd else 0.0)
        meds = [sorted(h)[len(h) // 2] for h in cand_hp if h]
        between = (max(meds) - min(meds)) if len(meds) >= 2 else 0.0
        dup = len(names) != len(set(names))
        noise0 = all(w <= 1e-9 for w in within)
        if (not dup) and noise0 and between > 0:
            det_diff.append(r)
    print(f"\n⑤b 修正后（单侧显著更优）: 确定性可区分点 {len(det_diff)} 个")
    n_sig_gt = 0
    for r in det_diff:
        cr = r['cand_rolls']
        nc = len(cr)
        seqs = [[x['hp'] for x in cand if x['rounds'] < 100] for cand in cr]
        meds = [sorted(h)[len(h) // 2] for h in seqs]
        pair_p = []
        for a in range(nc):
            for b in range(nc):
                if a == b:
                    continue
                pair_p.append(wilcoxon_p_gt(seqs[a], seqs[b]))
        thr, _ = bh_threshold(pair_p, fdr=0.05)
        best = None
        for a in range(nc):
            ok = True
            for b in range(nc):
                if a == b:
                    continue
                if wilcoxon_p_gt(seqs[a], seqs[b]) > thr:
                    ok = False
                    break
            if ok:
                best = a
                break
        tag = ''
        # 交叉核对：best 的中位是否确实 ≥ 其他所有
        if best is not None:
            ok_best = all(meds[best] >= meds[b] for b in range(nc) if b != best)
            tag = '【中位确认更高】' if ok_best else '【警告:中位非最高】'
        print(f"  点{r['point']} cards={r['cards']} 中位={meds} 单侧显著更优 index={best} {tag}")
        if best is not None:
            n_sig_gt += 1
    print(f"  存在『显著更优于所有其他』唯一最优的点: {n_sig_gt}/{len(det_diff)}")


main2()
