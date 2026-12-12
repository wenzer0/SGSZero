# -*- coding: utf-8 -*-
"""P3（自对弈首档）逐代读数 + 终评判据（2026-11-15，判据 18-19）。

读 full_dqn_p3_seed{1,2}.jsonl（rec + fixed 基线 + safety_valve2）与
eval_arms_p3_natural_seed{1,2}.jsonl（终评：本运行内重采样 ε，主判据）。
输出 data_rl/p3_result.log。实际数值 + 判定。
"""
import json, math, random


def load(prefix, mode, label):
    with open(f'data_rl/{prefix}_{mode}_{label}.jsonl', encoding='utf-8') as f:
        return json.loads(f.readline())


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def main():
    out = []
    out.append("=" * 88)
    out.append("P3（完整规则自对弈首档）逐代读数 + 终评判据（判据 18-19）")
    out.append("=" * 88)
    for sl, fn in (('seed1', 'data_rl/full_dqn_p3_seed1.jsonl'),
                   ('seed2', 'data_rl/full_dqn_p3_seed2.jsonl')):
        out.append(f"\n## [P3 {sl}] 逐代（rec 每 20 ep + selfplay 安全阀）")
        with open(fn, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if 'rec' in d:
                    r = d['rec']
                    out.append(
                        f"  ep{r['epoch']:>3d}: loss={r.get('loss')} relΔθ={r.get('rel_shift')} "
                        f"Qspan_syn={r.get('q_span_syn')} Qmean_syn={r.get('q_mean_syn')} "
                        f"ent_norm_in={r.get('ent_norm_in')} ti1实局={r.get('ti1_in_pct')}% "
                        f"弃牌槽1={r.get('d1_syn_pct')}% | {r.get('paired') or ''} | "
                        f"{r.get('selfplay') or ''}")
                elif 'final' in d:
                    fin = d['final']
                    out.append(f"  [内置终评(非判据)] vs ε agent={fin['vs_eps_agent_win'][0]} "
                               f"{fin['vs_eps_paired_diff']:+}pt CI{fin['vs_eps_diff_ci']} "
                               f"A/A={fin['aa_mismatch']}/50")
                elif 'safety_valve2' in d:
                    out.append(f"  [安全阀 FAIL] {d.get('note')} fixed={d.get('fixed_stats')}")
    out.append("\n## [P3 终评] eval_arms natural（本运行内重采样 ε，主判据）")
    for sl, sb in (('seed1', 20261127), ('seed2', 20281127)):
        r = load('eval_arms_p3', 'natural', sl)
        rows = r['rows']
        wa = sum(x['win'] for x in rows)
        wb = sum(x['win_b_eps'] for x in rows)
        c10 = sum(1 for x in rows if x['win'] == 1 and x['win_b_eps'] == 0)
        c01 = sum(1 for x in rows if x['win'] == 0 and x['win_b_eps'] == 1)
        c11 = sum(1 for x in rows if x['win'] == 1 and x['win_b_eps'] == 1)
        c00 = len(rows) - c10 - c01 - c11
        diffs = [x['win'] - x['win_b_eps'] for x in rows]
        rng = random.Random(5555)
        bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs)
                    for _ in range(4000))
        point = 100.0 * (c10 - c01) / len(rows)
        ci = [100.0 * bs[100], 100.0 * bs[3900]]
        me = mcnemar_p(c10, c01)
        runid = f"eval_arms_p3_natural_{sl}_seedbase{sb}"
        out.append(
            f"  [{sl}] A胜={100.0*wa/len(rows):.1f}% B胜(ε)={100.0*wb/len(rows):.1f}% "
            f"| {point:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
            f"| 2×2(AA={c11},AB={c10},BA={c01},BB={c00}) McNemar={me:.3e} "
            f"| ε扰动实际={r['eps_perturb_actual']} run_id={runid} "
            f"| 主判据(CI下界>0)={'成立' if ci[0] > 0 else '未达'} in_dim={r.get('in_dim')}")
    text = "\n".join(out)
    with open('data_rl/p3_result.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()