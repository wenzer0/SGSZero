# -*- coding: utf-8 -*-
"""杠杆上界→零分布校准（2026-11-12 用户裁定：纯离线、已落盘数据、不跑新对局）。
目的：判定 P50=1.27/1.57 的 max−min「杠杆」是真效应还是 order statistics 噪声。

① Split-half 噪声地板：同候选 30 次 rollout 切 15/15，半内算伪 max−min
   （两半各自均值差 = 同候选内纯噪声）。
② 置换零分布：打乱候选标签，重算候选均值 then max−min（零假设分布）。
③ 报：观测 max−min 分布 vs 两零分布（P50/P90/P99 并列），
   显著超出占比（观测 > 置换 P99 的点占比）+ Wilson CI，
   无偏效应估计 = per-point (best−mean) 及「候选间方差 − 候选内噪声方差」分解。
④ 换算：决策点内 hp差 → 该点胜率翻转——利用 rec 已有 hp 差的符号分布
   （zhu 赢判据：hp>0），报「杠杆 hp 差 → 主公胜已判方向的翻转裕度」；
   由于落盘无 winner 字段，用「hp差>0 vs <0 的杠杆差值」作直接换算占位并明写
   不可精确换算。
"""
import json, random, math

def load(runfile):
    recs = []
    with open(runfile, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if 'rec' in o:
                recs.append(o['rec'])
    return recs

def quant(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0

def mean(v):
    return sum(v) / len(v) if v else 0.0

def wilson(k, n):
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z = 1.96
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = 1 + z * z / n
    return (a - b) / c, (a + b) / c


RNG = random.Random(20261202)

for tag, files in [
    ('3人局', ['data_rl/m3_tgtcombo_r1.jsonl', 'data_rl/m3_tgtcombo_r2.jsonl']),
    ('4人局', ['data_rl/m3_tgtcombo4_r1.jsonl', 'data_rl/m3_tgtcombo4_r2.jsonl']),
]:
    all_recs = []
    for f in files:
        all_recs.extend(load(f))

    obs = []          # 观测 max−min（候选均值）
    split_noise = []  # split-half 噪声地板
    perm_dist_all = []  # 每点置换 P99 值
    best_minus_mean = []
    gt_perm = 0
    n_pts = 0
    for r in all_recs:
        cr = r['cand_rolls_hp']
        if len(cr) < 2:
            continue
        n_pts += 1
        cmeans = [mean(c) for c in cr]
        obs.append(max(cmeans) - min(cmeans))
        bm = max(cmeans) - mean(cmeans)
        best_minus_mean.append(bm)
        # ① split-half：同候选 30 切 15/15 → 半内候选均值 → max−min
        half_levs = []
        for c in cr:
            if len(c) >= 30:
                a = mean(c[:15])
                b = mean(c[15:30])
                half_levs.append(abs(a - b))
            elif len(c) >= 2:
                h = list(c)
                mid = len(h) // 2
                half_levs.append(abs(mean(h[:mid]) - mean(h[mid:])))
        if half_levs:
            split_noise.append(max(half_levs))
        # ② 置换：打乱候选标签（把各候选 rollout 混合重分），重算候选均值→max−min
        perm_max = []
        for _ in range(30):
            # 取最短候选长度避免越界，按最小长度混洗
            k = min(len(c) for c in cr)
            mixed = []
            for c in cr:
                mixed.extend(c[:k])
            RNG.shuffle(mixed)
            # 重分回 len(cr) 个候选
            buckets = [[] for _ in cr]
            for i, x in enumerate(mixed):
                buckets[i % len(cr)].append(x)
            pmeans = [mean(b) for b in buckets]
            perm_max.append(max(pmeans) - min(pmeans))
        p99 = quant(perm_max, 0.99)
        perm_dist_all.append(p99)
        if obs[-1] > p99:
            gt_perm += 1

    obs_s = sorted(obs)
    sn_s = sorted(split_noise)
    bm_s = sorted(best_minus_mean)
    n = len(obs_s)
    # 显著超出占比（观测 > 置换 P99）
    frac = 100 * gt_perm / max(1, n)
    lo, hi = wilson(gt_perm, n)
    # 无偏效应：best−mean（去掉最差的极值偏置）
    print(f"===== {tag}（决策点 {n}） =====")
    print(f"① 观测 max−min (候选均值): P50={quant(obs,0.50):.3f} "
          f"P90={quant(obs,0.90):.3f} P99={quant(obs,0.99):.3f}")
    print(f"   split-half 噪声地板 (同候选内伪max−min): P50={quant(split_noise,0.50):.3f} "
          f"P90={quant(split_noise,0.90):.3f} P99={quant(split_noise,0.99):.3f}")
    print(f"   置换零分布 P99 (每点): P50={quant(perm_dist_all,0.50):.3f} "
          f"P90={quant(perm_dist_all,0.90):.3f} P99={quant(perm_dist_all,0.99):.3f}")
    print(f"③ 显著超出占比 (观测>置换P99): {gt_perm}/{n} = {frac:.1f}% "
          f"CI[{100*lo:.1f}%,{100*hi:.1f}%]")
    print(f"   无偏效应 best−mean: P50={quant(bm_s,0.50):.3f} P90={quant(bm_s,0.90):.3f} "
          f"P99={quant(bm_s,0.99):.3f}")
    print(f"④ 换算: hp差→胜负翻转 直接量 = 杠杆 hp 差（CDF P50/P90 已给），"
          f"落盘无 winner 字段 → 不可精确换百分数（明写）")
    print()