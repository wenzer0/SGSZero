# -*- coding: utf-8 -*-
"""零分布校准通用准入门槛（2026-11-12 战略裁决固化，跑前冻结）。

用途：对任意新任务候选，「决策 → 结果杠杆」是否高于噪声地板的通用门槛。
输入：逐决策点的候选取样结果（每候选 ≥30 次 rollout 的连续量：hp差/回合数/
得分均可）。
输出四项（全部跑前冻结）：
  ① split-half 同候选内伪 max−min 噪声地板分布
  ② 完全随机置换零分布（每点 ≥200 次，随机分桶非 round-robin）
  ③ 观测 > 置换 P99 占比 + Wilson CI
  ④ 无偏效应 best−mean 分布
判据（冻结，跑后禁调）：观测 > 置换 P99 占比 ≥50% 且 Wilson CI 下界 >50%
  才允许投入；不过就换下一个候选。禁止调阈值/加局数/改分桶救判据。

用法：
  python src/train/diag_leverage_gate.py --jsonl X.jsonl --n_perm 200 \
         --label "候选名" [--var hp]
数据源格式：jsonl，每行 {"rec": {"cand_rolls_hp": [[...], [...]]}} 或
  {"rec": {"cand_rolls": [[...],[...]]}}；候选≥2，每候选≥30。
"""
import argparse, json, math, random, sys


def load_recs(runfile):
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


def mean(v):
    return sum(v) / len(v) if v else 0.0


def quant(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0


def wilson_ci(k, n):
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z = 1.96
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = 1 + z * z / n
    return (a - b) / c, (a + b) / c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jsonl', required=True)
    ap.add_argument('--n_perm', type=int, default=200, help='每点置换次数（冻结≥200）')
    ap.add_argument('--label', default='candidate')
    ap.add_argument('--min_rolls', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261205)
    args = ap.parse_args()

    recs = load_recs(args.jsonl)
    rng = random.Random(args.seed)
    obs, splitn, perm_p99s, bm = [], [], [], []
    gt = 0
    n = 0
    used = 0
    for r in recs:
        cr = r.get('cand_rolls_hp') or r.get('cand_rolls')
        if not cr or len(cr) < 2:
            continue
        if any(len(c) < args.min_rolls for c in cr):
            continue
        n += 1
        cm = [mean(c) for c in cr]
        lev = max(cm) - min(cm)
        obs.append(lev)
        bm.append(max(cm) - mean(cm))
        # ① split-half 同候选伪 max−min
        hl = []
        for c in cr:
            if len(c) >= 2 * max(1, args.min_rolls // 2):
                half = min(len(c) // 2, len(c) - len(c) // 2)
                if half > 0:
                    hl.append(abs(mean(c[:half]) - mean(c[half:2 * half])))
        # 保守：用前 min_rolls 且切半
        hl = []
        for c in cr:
            c0 = c[:args.min_rolls]
            half = args.min_rolls // 2
            if half > 0:
                hl.append(abs(mean(c0[:half]) - mean(c0[half:2 * half])))
        if hl:
            splitn.append(max(hl))
        # ② 完全随机置换（随机分桶，禁 round-robin）
        k = min(len(c) for c in cr)
        pool = []
        for c in cr:
            pool.extend(c[:k])
        L = len(pool)
        nb = len(cr)
        per = []
        for _ in range(args.n_perm):
            rng.shuffle(pool)
            pb = []
            for b in range(nb):
                seg = pool[b * L // nb:(b + 1) * L // nb]
                pb.append(mean(seg))
            per.append(max(pb) - min(pb))
        p99 = quant(per, 0.99)
        perm_p99s.append(p99)
        if lev > p99:
            gt += 1

    # ③ 观测>置换P99 占比 + Wilson CI
    frac = 100 * gt / max(1, n)
    lo, hi = wilson_ci(gt, n)
    print(f"===== 准入门槛 · {args.label} =====")
    print(f"  决策点 n={n}（候选≥2、每候选≥{args.min_rolls} roll）")
    print(f"  ① split-half 噪声地板: P50={quant(splitn,0.50):.3f} "
          f"P90={quant(splitn,0.90):.3f} (n={len(splitn)})")
    print(f"  ② 完全随机置换零分布 P99（每点{args.n_perm}次）: "
          f"分布 P50={quant(perm_p99s,0.50):.3f} P90={quant(perm_p99s,0.90):.3f}")
    print(f"  ③ 观测>置换P99 占比: {gt}/{n} = {frac:.1f}% "
          f"CI[{100*lo:.1f}%,{100*hi:.1f}%]")
    print(f"  ④ 无偏效应 best−mean: P50={quant(bm,0.50):.3f} "
          f"P90={quant(bm,0.90):.3f} P99={quant(bm,0.99):.3f}")
    print(f"  观测 max−min 分布: P50={quant(obs,0.50):.3f} "
          f"P90={quant(obs,0.90):.3f} P99={quant(obs,0.99):.3f}")
    # 冻结判据
    gate = (frac >= 50.0 and 100 * lo > 50.0)
    print(f"  → 判据（冻结：观测>置换P99占比≥50% 且 CI 下界>50%）: "
          f"{'通过 → 允许投入' if gate else '未过 → 换下一个候选，禁止调阈值'}")
    print()


if __name__ == '__main__':
    main()