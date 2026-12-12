# -*- coding: utf-8 -*-
"""基线 A/B 统计器（2026-11-15 把关方裁定第 7-8 条）。

基线 A（第 7 条）：agent ckpt 上 A/A 独立 ≥5 批 × N=300 → 低胜率区噪声地板实际
极差；与 5.6pt（高区 42.7-48.3%）、1.7pt（低区 BC ckpt 3.7-5.3%）并列，
各自标注适用胜率区间。
基线 B（第 8 条）：复用 eval_arms.py 同一三臂干预标志、同批牌同 seed 同脚本，
策略源=a 格强策略（RuleAI 原生）。报三臂主胜、逐局配对点差+CI、BH-FDR(0.05)、
掉敌/自损/回合。事前判据：②vs③ 显著 → 目标维在强策略上有杠杆（下一档唯一
变量=让 agent 维持目标维的损失项）；不显著 → 目标维非杠杆（下一档唯一变量=
reward/信号结构）；中间态如实报数，不预判方向。

统计实现与 A′ 完全同源（from analyze_arms import 同一 paired_stats/bh_fdr）。
"""
import json
from analyze_arms import paired_stats, bh_fdr, row_stats


def load(prefix, mode, label):
    with open(f'data_rl/{prefix}_{mode}_{label}.jsonl', encoding='utf-8') as f:
        return json.loads(f.readline())


def main():
    out = []
    out.append("=" * 88)
    out.append("基线 A/B 读数（把关方裁定 2026-11-15 第 7-8 条；实际数字+判定）")
    out.append("=" * 88)

    # ---------------- 基线 A ----------------
    out.append("\n## 基线 A：agent ckpt A/A 独立 5 批×双 seed ckpt，N=300/批（低胜率区实际地板）")
    AAS = [(1, '20410001'), (1, '20420002'), (1, '20430003'), (1, '20440004'),
           (1, '20450005'), (2, '20410001'), (2, '20420002'), (2, '20430003'),
           (2, '20440004'), (2, '20450005')]
    per = {'seed1': {}, 'seed2': {}}
    for sd, bb in AAS:
        # seed1/seed2 ckpt 分前缀落盘，避免同 base 文件名互相覆盖（v1 碰撞缺陷）
        r = load(f'eval_arms_ab{sd}', 'natural', bb)
        ws = [x['win'] for x in r['rows']]
        wr = 100.0 * sum(ws) / len(ws)
        per[f'seed{sd}'][bb] = wr
        out.append(f"  seed{sd} ckpt base={bb}: 自然主胜 {wr:.1f}%")
    for sl in ('seed1', 'seed2'):
        vals = list(per[sl].values())
        out.append(f"  [{sl} ckpt] 5 批={[f'{v:.1f}' for v in vals]} 极差="
                   f"{max(vals) - min(vals):.1f}pt 适用区间 {min(vals):.1f}-{max(vals):.1f}%")
    allv = [v for d in per.values() for v in d.values()]
    out.append(f"  [合并双 ckpt] 10 批极差={max(allv) - min(allv):.1f}pt "
               f"适用区间 {min(allv):.1f}-{max(allv):.1f}%")
    out.append("  并列标注：5.6pt = 高区（规则主公 A/A 5 批 42.7-48.3%，p1_supp(c)）；"
               "1.7pt = 低区（BC ckpt 5 批 3.7-5.3%，既有记录）；本行 = agent ep120 低区实际地板")

    # ---------------- 基线 B ----------------
    out.append("\n## 基线 B：a 格强策略（规则 AI 原生出牌+目标打分）三臂，同批牌同 seed 同脚本")
    merged = {'natural': [], 'force_ti1': [], 'force_ti0': []}
    for sl in ('seed1', 'seed2'):
        arms = {m: load('eval_arms_b', m, sl)
                for m in ('natural', 'force_ti1', 'force_ti0')}
        out.append(f"\n[{sl}] N=300/臂 seedbase={arms['natural']['seedbase']} "
                   f"env={arms['natural']['env_hash']}")
        for m in ('natural', 'force_ti1', 'force_ti0'):
            rows = arms[m]['rows']
            s = row_stats(rows)
            v = paired_stats([r['win'] for r in rows],
                             [r['win_b_eps'] for r in rows])
            out.append(f"  {m:9s} 主胜 {s['win_pct']:.1f}% | vs ε {v['point_pt']:+.1f}pt "
                       f"CI[{v['ci_pt'][0]:+.1f},{v['ci_pt'][1]:+.1f}] | "
                       f"掉敌 {s['dead_fans_mean']:.2f} 自损 {s['self_loss_mean']:.2f} "
                       f"回合 {s['rounds_mean']:.1f}(stall {s['stall_games']}) | "
                       f"ti1率 {s['ti1_rate_pct']:.1f}%(plays {s['plays']}) "
                       f"fail {s['fails']} | eps_actual {arms[m]['eps_perturb_actual']}")
            merged[m] += rows
        pair_ps = []
        pair_map = {}
        for (mx, my) in (('natural', 'force_ti1'), ('natural', 'force_ti0'),
                         ('force_ti1', 'force_ti0')):
            p = paired_stats([r['win'] for r in arms[mx]['rows']],
                             [r['win'] for r in arms[my]['rows']])
            pair_map[f'{mx}__{my}'] = p
            pair_ps.append(p['mcnemar'])
            out.append(f"  {mx:9s} vs {my:9s}: point={p['point_pt']:+.1f}pt "
                       f"CI[{p['ci_pt'][0]:+.1f},{p['ci_pt'][1]:+.1f}] "
                       f"2x2(winA_winB={p['cnt']['winA_winB']},"
                       f"winA_loseB={p['cnt']['winA_loseB']},"
                       f"loseA_winB={p['cnt']['loseA_winB']},"
                       f"loseA_loseB={p['cnt']['loseA_loseB']}) "
                       f"McNemar={p['mcnemar']:.3e}")
        rej = bh_fdr(pair_ps)
        arms['pairs'] = pair_map
        arms['fdr'] = {'p': pair_ps, 'rejected_idx': sorted(rej)}
        out.append(f"  FDR(0.05) p={[round(x, 4) for x in pair_ps]} "
                   f"rejected_idx={arms['fdr']['rejected_idx']}")

    # pooled B
    out.append("\n[pooled seed1+seed2] N=600/臂")
    pool_map = {}
    for (mx, my) in (('natural', 'force_ti1'), ('natural', 'force_ti0'),
                     ('force_ti1', 'force_ti0')):
        p = paired_stats([r['win'] for r in merged[mx]],
                         [r['win'] for r in merged[my]])
        pool_map[f'{mx}__{my}'] = p
        out.append(f"  {mx:9s} vs {my:9s}: point={p['point_pt']:+.1f}pt "
                   f"CI[{p['ci_pt'][0]:+.1f},{p['ci_pt'][1]:+.1f}] "
                   f"2x2(winA_winB={p['cnt']['winA_winB']},"
                   f"winA_loseB={p['cnt']['winA_loseB']},"
                   f"loseA_winB={p['cnt']['loseA_winB']},"
                   f"loseA_loseB={p['cnt']['loseA_loseB']}) "
                   f"McNemar={p['mcnemar']:.3e}")
    pool_ps = [pool_map['natural__force_ti1']['mcnemar'],
               pool_map['natural__force_ti0']['mcnemar'],
               pool_map['force_ti1__force_ti0']['mcnemar']]
    pool_rej = bh_fdr(pool_ps)
    out.append(f"  FDR(0.05) p={[round(x, 4) for x in pool_ps]} "
               f"rejected_idx={sorted(pool_rej)}")

    # ---------------- 基线 B 判定（事前判据逐字） ----------------
    def ci_excl0(c):
        return not (c[0] <= 0 <= c[1])

    out.append("\n## 基线 B 判定（事前判据：②vs③ 显著 → 杠杆；不显著 → 非杠杆；中间态如实报数）")
    for slx, src in (('seed1', per), ):
        pass
    # 逐 seed + pooled
    for tag, src in (('[seed1]', None), ('[seed2]', None), ('[pooled]', None)):
        pass
    # 直接读取已算结果重新组织
    blocks = {}
    for sl in ('seed1', 'seed2'):
        arms = {m: load('eval_arms_b', m, sl) for m in ('natural', 'force_ti1', 'force_ti0')}
        pair_map = {}
        for (mx, my) in (('natural', 'force_ti1'), ('natural', 'force_ti0'),
                         ('force_ti1', 'force_ti0')):
            pair_map[f'{mx}__{my}'] = paired_stats(
                [r['win'] for r in arms[mx]['rows']],
                [r['win'] for r in arms[my]['rows']])
        blocks[sl] = pair_map
    blocks['pooled'] = pool_map
    for tag, pm in (('[seed1]', blocks['seed1']), ('[seed2]', blocks['seed2']),
                    ('[pooled]', blocks['pooled'])):
        p23 = pm['force_ti1__force_ti0']
        sig = ci_excl0(p23['ci_pt']) or p23['mcnemar'] < 0.05
        if sig:
            verdict = (f"②vs③ 显著（point={p23['point_pt']:+.1f}pt "
                       f"CI[{p23['ci_pt'][0]:+.1f},{p23['ci_pt'][1]:+.1f}] "
                       f"McNemar={p23['mcnemar']:.2e}）→ 目标维在强策略上有杠杆；"
                       f"下一档唯一变量 = 让 agent 维持目标维的损失项，其余全部冻结")
        else:
            verdict = (f"②vs③ 不显著（point={p23['point_pt']:+.1f}pt "
                       f"CI[{p23['ci_pt'][0]:+.1f},{p23['ci_pt'][1]:+.1f}] "
                       f"McNemar={p23['mcnemar']:.2e}）→ 目标维非杠杆；"
                       f"下一档唯一变量 = reward / 信号结构，其余全部冻结")
        out.append(f"{tag} {verdict}")
        # 中间态如实记录（其余两对显著与否一并给）
        for k in ('natural__force_ti1', 'natural__force_ti0'):
            p = pm[k]
            sigk = ci_excl0(p['ci_pt']) or p['mcnemar'] < 0.05
            out.append(f"   观察（不预判方向）：{k} point={p['point_pt']:+.1f}pt "
                       f"CI[{p['ci_pt'][0]:+.1f},{p['ci_pt'][1]:+.1f}] "
                       f"McNemar={p['mcnemar']:.2e} 显著={sigk}")

    text = "\n".join(out)
    with open('data_rl/baselines_ab.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()