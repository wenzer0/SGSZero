# -*- coding: utf-8 -*-
"""A′ 三臂反事实干预·统计器（2026-11-15）。

读 data_rl/eval_arms_{mode}_{seed1|seed2}.jsonl（eval_arms.py 落盘），计算：
  每臂×每 seed：主胜、vs ε0.2 配对差点估计+bootstrap CI、配对 2×2 四格（标准键序
  附键名）、McNemar 精确 p、掉敌/自损/回合数、ti1 实局使用率、mask 后按有效槽
  归一化联合熵均值；臂对臂三对含 BH-FDR(0.05)；跨 seed 合并同一套。
输出 data_rl/a_prime_arms_result.json + 可读 data_rl/a_prime_arms.log。
"""
import json, math, random


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = 0.0
    for k in range(b, n + 1):
        p_ge += math.comb(n, k) * 0.5 ** n
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def bh_fdr(ps, alpha=0.05):
    """BH-FDR(alpha)。返回 (sorted 列表 [(p, reject)], 显著 p 索引集)。"""
    m = len(ps)
    order = sorted(range(m), key=lambda i: (ps[i], i))
    srt = [ps[i] for i in order]
    cut = -1
    for k in range(1, m + 1):
        if srt[k - 1] <= (k / m) * alpha:
            cut = k
    reject = set(order[:cut]) if cut >= 0 else set()
    return reject


def paired_stats(ws_a, ws_b, seed=31337, iters=4000):
    """逐局配对。ws_x 为同序 win 向量 (0/1)。返回点估计/CI/2×2/McNemar。"""
    n = len(ws_a)
    c10 = sum(1 for a, b in zip(ws_a, ws_b) if a == 1 and b == 0)
    c01 = sum(1 for a, b in zip(ws_a, ws_b) if a == 0 and b == 1)
    c11 = sum(1 for a, b in zip(ws_a, ws_b) if a == 1 and b == 1)
    c00 = n - c10 - c01 - c11
    diffs = [a - b for a, b in zip(ws_a, ws_b)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(iters))
    return {
        'point_pt': 100.0 * (c10 - c01) / n,
        'ci_pt': [100.0 * bs[100], 100.0 * bs[3900]],
        'cnt': {'winA_winB': c11, 'winA_loseB': c10,
                'loseA_winB': c01, 'loseA_loseB': c00},
        'mcnemar': mcnemar_p(c10, c01),
    }


def load(mode, seed_label):
    with open(f'data_rl/eval_arms_{mode}_{seed_label}.jsonl', encoding='utf-8') as f:
        return json.loads(f.readline())


def row_stats(rows):
    n = len(rows)
    wins = [r['win'] for r in rows]
    ti1 = sum(r['ti1'] for r in rows)
    plays = sum(r['plays'] for r in rows)
    len2 = sum(r['len2'] for r in rows)
    passes = sum(r['passes'] for r in rows)
    fails = sum(r['fails'] for r in rows)
    ents = [r['ent_mean'] for r in rows if r.get('ent_mean') is not None]
    loss = [r['hp_first'] - r['zhu_hp_final'] for r in rows
            if r.get('hp_first') is not None]
    return {
        'win_pct': 100.0 * sum(wins) / n,
        'ti1_plays': ti1,
        'plays': plays,
        'ti1_rate_pct': 100.0 * ti1 / max(1, plays),
        'len2_plays': len2,
        'len2_share_pct': 100.0 * len2 / max(1, plays),
        'passes': passes, 'fails': fails,
        'rounds_mean': sum(r['rounds'] for r in rows) / n,
        'stall_games': sum(r['stall'] for r in rows),
        'dead_fans_mean': sum(r['dead_fans'] for r in rows) / n,
        'zhu_kill_mean': sum(r['zhu_kill'] for r in rows) / n,
        'self_loss_mean': (sum(loss) / len(loss)) if loss else None,
        'ent_norm_mean': (sum(ents) / len(ents)) if ents else None,
    }


def build(mode_map, seeds):
    """mode_map: {seed_label: {mode: rows}}。返回统计 dict。"""
    out = {}
    for sl in seeds:
        arms = {}
        for mode in ('natural', 'force_ti1', 'force_ti0'):
            res = mode_map[sl][mode]
            rows = res['rows']
            arms[mode] = {'rows': rows, 'rows_n': len(rows),
                          'meta': {k: res[k] for k in
                                   ('ckpt', 'seedbase', 'N', 'n_slots',
                                    'n_discard', 'env_hash', 'eps',
                                    'eps_perturb_actual', 'script_hash')}}
        arms['stats'] = {m: row_stats(rows) for m, rows in
                         ((m, arms[m]['rows']) for m in ('natural', 'force_ti1', 'force_ti0'))}
        arms['vs_eps'] = {}
        for m in ('natural', 'force_ti1', 'force_ti0'):
            ws_a = [r['win'] for r in arms[m]['rows']]
            ws_b = [r['win_b_eps'] for r in arms[m]['rows']]
            arms['vs_eps'][m] = paired_stats(ws_a, ws_b)
        arms['pairs'] = {}
        pair_ps = []
        for (mx, my) in (('natural', 'force_ti1'), ('natural', 'force_ti0'),
                         ('force_ti1', 'force_ti0')):
            ws_x = [r['win'] for r in arms[mx]['rows']]
            ws_y = [r['win'] for r in arms[my]['rows']]
            st = paired_stats(ws_x, ws_y)
            arms['pairs'][f'{mx}__{my}'] = st
            pair_ps.append(st['mcnemar'])
        rej = bh_fdr(pair_ps)
        arms['pairs_fdr'] = {
            'tests': ['natural__force_ti1', 'natural__force_ti0',
                      'force_ti1__force_ti0'],
            'rejected_idx': sorted(rej),
            'p_vals': pair_ps,
        }
        out[sl] = arms
    return out


def fmt_pair(p):
    return (f"point={p['point_pt']:+.1f}pt CI[{p['ci_pt'][0]:+.1f},{p['ci_pt'][1]:+.1f}] "
            f"2x2(winA_winB={p['cnt']['winA_winB']}, "
            f"winA_loseB={p['cnt']['winA_loseB']}, "
            f"loseA_winB={p['cnt']['loseA_winB']}, "
            f"loseA_loseB={p['cnt']['loseA_loseB']}) "
            f"McNemar={p['mcnemar']:.3e}")


def main():
    seeds = ('seed1', 'seed2')
    mode_map = {sl: {m: load(m, sl) for m in ('natural', 'force_ti1', 'force_ti0')}
                for sl in seeds}
    out = build(mode_map, seeds)

    lines = []
    lines.append("=" * 88)
    lines.append("A′ 三臂零训练反事实干预判别·读数（eval_arms.py / analyze_arms.py）")
    lines.append("=" * 88)

    # 每臂必报
    for sl in seeds:
        arms = out[sl]
        lines.append(f"\n## [{sl}] 每臂必报（N=300/臂，同批 seedbase={arms['natural']['meta']['seedbase']}，"
                     f"env hash={arms['natural']['meta']['env_hash']}）")
        lines.append("臂 | 主胜 | vs_eps配对差(pt/CI) | 2x2(臂胜ε负,臂负ε胜,双负,双胜) | "
                     "McNemar | 掉敌均 | 自损均 | 回合均(stall) | ti1率 | len2占 | 归一化熵 | pass | fail")
        for m in ('natural', 'force_ti1', 'force_ti0'):
            s = arms['stats'][m]
            v = arms['vs_eps'][m]
            lines.append(
                f"{m:9s} | {s['win_pct']:.1f}% | {v['point_pt']:+.1f}pt "
                f"CI[{v['ci_pt'][0]:+.1f},{v['ci_pt'][1]:+.1f}] | "
                f"({v['cnt']['winA_loseB']},{v['cnt']['loseA_winB']},"
                f"{v['cnt']['loseA_loseB']},{v['cnt']['winA_winB']}) | "
                f"{v['mcnemar']:.2e} | {s['dead_fans_mean']:.2f} | "
                f"{s['self_loss_mean']:.2f} | {s['rounds_mean']:.1f}({s['stall_games']}/{arms['natural']['rows_n']}) | "
                f"{s['ti1_rate_pct']:.1f}%({s['ti1_plays']}/{s['plays']}) | "
                f"{s['len2_share_pct']:.1f}% | {s['ent_norm_mean']:.4f} | "
                f"{s['passes']} | {s['fails']}")

    # 臂对臂（判据输入）
    for sl in seeds:
        arms = out[sl]
        lines.append(f"\n## [{sl}] 臂对臂配对（同批同 seed；BH-FDR(0.05) 3 检验）")
        for (mx, my) in (('natural', 'force_ti1'), ('natural', 'force_ti0'),
                         ('force_ti1', 'force_ti0')):
            p = arms['pairs'][f'{mx}__{my}']
            lines.append(f"  {mx:9s} vs {my:9s}: {fmt_pair(p)}")
        lines.append(f"  FDR: p={arms['pairs_fdr']['p_vals']} "
                     f"rejected_idx={arms['pairs_fdr']['rejected_idx']}")

    # 合并（双 seed 600 局）
    merged = {'natural': [], 'force_ti1': [], 'force_ti0': []}
    for sl in seeds:
        for m in merged:
            merged[m] += out[sl][m]['rows']
    lines.append("\n## [pooled seed1+seed2] 臂对臂配对（N=600/臂，同批同 seed 全集）")
    mm = {}
    for m in merged:
        ws = [r['win'] for r in merged[m]]
        mm[m] = ws
        s = row_stats(merged[m])
        lines.append(f"  {m:9s}: 主胜 {s['win_pct']:.1f}% | ti1率 {s['ti1_rate_pct']:.1f}% | "
                     f"归一化熵 {s['ent_norm_mean']:.4f} | 掉敌 {s['dead_fans_mean']:.2f} | "
                     f"自损 {s['self_loss_mean']:.2f} | 回合 {s['rounds_mean']:.1f}")
    pool_ps = []
    for (mx, my) in (('natural', 'force_ti1'), ('natural', 'force_ti0'),
                     ('force_ti1', 'force_ti0')):
        p = paired_stats(mm[mx], mm[my])
        lines.append(f"  {mx:9s} vs {my:9s}: {fmt_pair(p)}")
        pool_ps.append(p['mcnemar'])
    pool_rej = bh_fdr(pool_ps)
    lines.append(f"  FDR: p={pool_ps} rejected_idx={sorted(pool_rej)}")

    # 判定（事前判据，写死）
    lines.append("\n## 判定（按事前判据逐字执行；5.6pt 噪声地板= A/A 5批×N=300 极差）")
    for sl in seeds:
        arms = out[sl]
        s1 = arms['stats']['natural']
        s2 = arms['stats']['force_ti1']
        s3 = arms['stats']['force_ti0']
        d21 = s2['win_pct'] - s1['win_pct']
        d31 = s3['win_pct'] - s1['win_pct']
        d23 = s2['win_pct'] - s3['win_pct']
        p21 = arms['pairs']['natural__force_ti1']
        p31 = arms['pairs']['natural__force_ti0']
        p23 = arms['pairs']['force_ti1__force_ti0']
        ci_excl0 = (lambda c: not (c[0] <= 0 <= c[1]))
        sig21 = ci_excl0(p21['ci_pt']) or p21['mcnemar'] < 0.05
        sig31 = ci_excl0(p31['ci_pt']) or p31['mcnemar'] < 0.05
        sig23 = ci_excl0(p23['ci_pt']) or p23['mcnemar'] < 0.05
        within_floor = abs(d21) <= 5.6 and abs(d31) <= 5.6
        if within_floor:
            verdict = ("未检出：②③ 与 ① 的点差均落在 5.6pt 噪声地板内"
                       f"（②-①={d21:+.1f}pt, ③-①={d31:+.1f}pt）→ 目标维在当前配置下未检出因果杠杆")
        elif sig21 and sig31 and (not sig23) and d23 > 0:
            verdict = ("杠杆：②③ 与 ① 均差异显著且②优于③ → 目标维是因果杠杆")
        elif sig23 and d23 > 0:
            verdict = ("杠杆方向：② 显著优于 ③（同卡仅目标索引不同）→ 目标维有因果杠杆且 ti1 相对 ti0 更优")
        elif sig23 and d23 < 0:
            verdict = ("中间态：②③ 显著差异但 ③ 优于 ②（目标选择改变结局、判据 L2 分支要求②优于③不成立）→ 如实报数，不预判方向，判据未分配该形状下一档动作")
        else:
            verdict = ("中间态：差异形状未命中判据两个分支 → 如实报数，不预判方向，判据未分配该形状下一档动作")
        lines.append(f"\n[{sl}] ①={s1['win_pct']:.1f}% ②={s2['win_pct']:.1f}% "
                     f"③={s3['win_pct']:.1f}% | Δ②-①={d21:+.1f} Δ③-①={d31:+.1f} "
                     f"Δ②-③={d23:+.1f} | sig(21,31,23)=({sig21},{sig31},{sig23}) "
                     f"| within_floor={within_floor}")
        lines.append(f"  判定：{verdict}")
    # pooled 判定
    s1 = row_stats(merged['natural']); s2 = row_stats(merged['force_ti1'])
    s3 = row_stats(merged['force_ti0'])
    d21 = s2['win_pct'] - s1['win_pct']; d31 = s3['win_pct'] - s1['win_pct']
    d23 = s2['win_pct'] - s3['win_pct']
    p21 = paired_stats(mm['natural'], mm['force_ti1'])
    p31 = paired_stats(mm['natural'], mm['force_ti0'])
    p23 = paired_stats(mm['force_ti1'], mm['force_ti0'])
    ci_excl0 = (lambda c: not (c[0] <= 0 <= c[1]))
    sig21 = ci_excl0(p21['ci_pt']) or p21['mcnemar'] < 0.05
    sig31 = ci_excl0(p31['ci_pt']) or p31['mcnemar'] < 0.05
    sig23 = ci_excl0(p23['ci_pt']) or p23['mcnemar'] < 0.05
    within_floor = abs(d21) <= 5.6 and abs(d31) <= 5.6
    if within_floor:
        verdict = ("未检出：②③ 与 ① 的点差均落在 5.6pt 噪声地板内"
                   f"（②-①={d21:+.1f}pt, ③-①={d31:+.1f}pt）→ 目标维在当前配置下未检出因果杠杆")
    elif sig23 and d23 > 0:
        verdict = ("杠杆方向：② 显著优于 ③（同卡仅目标索引不同）→ 目标维有因果杠杆且 ti1 相对 ti0 更优")
    elif sig23 and d23 < 0:
        verdict = ("中间态：②③ 显著差异但 ③ 优于 ② → 如实报数，不预判方向，判据未分配该形状下一档动作")
    else:
        verdict = ("中间态：差异形状未命中判据两个分支 → 如实报数，不预判方向")
    lines.append(f"\n[pooled] ①={s1['win_pct']:.1f}% ②={s2['win_pct']:.1f}% "
                 f"③={s3['win_pct']:.1f}% | Δ②-①={d21:+.1f} Δ③-①={d31:+.1f} "
                 f"Δ②-③={d23:+.1f} | sig(21,31,23)=({sig21},{sig31},{sig23}) "
                 f"| within_floor={within_floor}")
    lines.append(f"  判定：{verdict}")

    text = "\n".join(lines)
    with open('data_rl/a_prime_arms.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    res = {'per_seed': {sl: {k: v for k, v in out[sl].items() if k != 'rows'}
                        for sl in seeds},
           'pooled_wins': {m: (sum(1 for r in merged[m] if r['win']),
                               len(merged[m])) for m in merged}}
    with open('data_rl/a_prime_arms_result.json', 'w', encoding='utf-8') as f:
        f.write(json.dumps(res, ensure_ascii=False, indent=1))
    print(text)


if __name__ == '__main__':
    main()