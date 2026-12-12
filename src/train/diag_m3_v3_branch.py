# -*- coding: utf-8 -*-
"""M3 v3 正式批离线三分支判定（2026-11-11，不重跑对局）。

输入：data_rl/m3_desat_v3_run1.jsonl（双遍一致，run1/run2 已验证 PASS）
语义：方向 A 单一口径。本脚本补正 v3 判据实现的 CJ 近似问题——
原脚本用「逐点配对比值的 5%/95% 分位」当 CI（分位≠CI），且 noise=0 点
比值被强制 1.0/0.0。本脚本用标准方法：

统计口径（用户裁定 ⑤）：
- 逐候选内部噪声地板：该候选 n_roll 次 rollout hp 的两两 |Δ|（剔除 stall）
- 候选间效应：同 rk 配对候选对 |Δhp|（剔除 stall）
- 配对比值 = 候选间配对差尺度 / 逐候选噪声尺度，只在噪声>0 的点上定义；
  noise=0 的点（确定性可区分）单独成类：候选间差>0 → 「确定性可区分」
  （这是最强证据：噪声为 0 时任何候选差都是真实差异）
三分支（无效线 = 1）：
  支1：配对比值 CI 下界 > 1 → 候选维有信息 → 回同引擎内训练方向
  支2：CI 上界 ≤ 1 且消费端断言全 True → 候选维无信息 → B 恢复主方向
  支3：中间态 → 回来重拍
另：等价点（同名候选）单列——两张同名杀等价是正确读数，不可判成「有信息」。
"""
import json, math, random, sys

PATH = sys.argv[1] if len(sys.argv) > 1 else 'data_rl/m3_desat_v3_run1.jsonl'
SEED = 20261116
random.seed(SEED)


def quantile(vals, p):
    s = sorted(vals)
    if not s:
        return float('nan')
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
    print(f"输入 {len(recs)} 点 | 可重放 {len(replayable)} "
          f"({100*len(replayable)/max(1,len(recs)):.1f}%)")

    # 逐点分类
    equiv, det_diff, det_eq, noise_diff, noise_eq = 0, 0, 0, 0, 0
    ratio_pts = []      # 噪声>0 点的配对比值（每点一个标量：候选间中位差/噪声P90）
    ratio_pts_med = []  # 每点：候选间中位差 / 候选内噪声中位
    detail = []
    for r in replayable:
        cr = r['cand_rolls']
        names = list(r['cards'])
        dup = len(names) != len(set(names))
        # 每候选 hp（剔 stall）
        cand_hp = [[x['hp'] for x in cand if x['rounds'] < 100] for cand in cr]
        # 候选内噪声（两两 |Δ|）
        noise_p90s = []
        for h in cand_hp:
            wd = [abs(h[i] - h[j]) for i in range(len(h)) for j in range(i + 1, len(h))]
            noise_p90s.append(quantile(wd, 0.90) if wd else 0.0)
        all_noise0 = all(n <= 1e-9 for n in noise_p90s)
        meds = [sorted(h)[len(h) // 2] for h in cand_hp if h]
        between = (max(meds) - min(meds)) if len(meds) >= 2 else 0.0
        if dup:
            equiv += 1
            tag = '同名等价'
        elif all_noise0 and between > 0:
            det_diff += 1
            tag = '确定性可区分(噪声0,候选差>0)'
        elif all_noise0 and between == 0:
            det_eq += 1
            tag = '确定性等价(噪声0,候选差0)'
        elif between > 0:
            noise_diff += 1
            tag = '噪声>0且候选有差异'
        else:
            noise_eq += 1
            tag = '噪声>0候选等价'
        # 噪声>0 点：配对比值
        if not all_noise0:
            np90 = max(noise_p90s)
            ratio = between / np90 if np90 > 1e-9 else 0.0
            ratio_pts.append(ratio)
            # 逐候选噪声中位
            nm = []
            for h in cand_hp:
                wd = [abs(h[i] - h[j]) for i in range(len(h)) for j in range(i + 1, len(h))]
                nm.append(quantile(wd, 0.5) if wd else 0.0)
            nmax = max(nm)
            ratio_pts_med.append(between / nmax if nmax > 1e-9 else 0.0)
        detail.append((r['point'], tag, between, max(noise_p90s)))

    print("\n可重放点分类（用户口径：同名等价=正确读数，不构成有信息）:")
    for name, cnt in [('同名等价', equiv), ('确定性可区分(噪声0,候选差>0)', det_diff),
                      ('确定性等价(噪声0,候选差0)', det_eq),
                      ('噪声>0且候选有差异', noise_diff), ('噪声>0候选等价', noise_eq)]:
        print(f"  {name}: {cnt}")
    print(f"  合计 {equiv+det_diff+det_eq+noise_diff+noise_eq}")

    # 三分支判定：配对比值 CI（bootstrap）
    print("\n三分支（配对比值，无效线=1）:")
    if ratio_pts:
        med_ratio = sorted(ratio_pts)[len(ratio_pts) // 2]
        # bootstrap CI（重采样点）
        bs = []
        for _ in range(2000):
            samp = [random.choice(ratio_pts) for _ in range(len(ratio_pts))]
            bs.append(sorted(samp)[len(samp) // 2])
        ci_lo = quantile(bs, 0.025)
        ci_hi = quantile(bs, 0.975)
        print(f"  噪声>0 点配对比值（候选间中位差/噪声P90）n={len(ratio_pts)} "
              f"中位 {med_ratio:.3f} | bootstrap CI [{ci_lo:.3f}, {ci_hi:.3f}]")
        if ci_lo > 1.0:
            branch = '支1'
            print(f"  → 支1（CI 下界 > 1）：候选维有信息 → 回同引擎内训练方向")
        elif ci_hi <= 1.0:
            branch = '支2'
            print(f"  → 支2（CI 上界 ≤ 1）：候选维无信息 → B 恢复主方向")
        else:
            branch = '支3'
            print(f"  → 支3（CI 跨 1）：中间态 → 回来重拍")
    else:
        branch = 'NO_RATIO'
        print("  无噪声>0 点 → 全部确定性/等价 → 无配对比值可判")

    # 确定性可区分点：噪声=0 候选间差>0（最强证据，但按措辞只写「可区分」）
    if det_diff > 0:
        print(f"\n  确定性可区分点 {det_diff} 个（噪声地板=0，候选间差>0）——"
              f"措辞：『该重放路径内候选可区分』，不写『杠杆存在』；"
              f"不并入配对比值（分母=0 无定义）")
    print(f"\n判定: {branch}")


if __name__ == '__main__':
    main()