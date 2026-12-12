# -*- coding: utf-8 -*-
"""第八档（P2）逐代读数 + 终评判据统计器（2026-11-15 把关方裁定第 15-16 条）。

读 full_dqn_p2_seed{1,2}.jsonl（逐代 rec）与 eval_arms_p2_natural_seed{1,2}.jsonl
（终评：eval_arms natural agent，N=300，本运行内重采样 ε 基线，扰动计数断言）。
输出 data_rl/p2_result.log。实际数值 + 判定，不交方案说明。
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
    out.append("第八档（P2，per-trajectory 优势 target）逐代读数 + 终评判据")
    out.append("=" * 88)

    # ---- 逐代机制量（rec 行，每 20 ep） ----
    for sl, fn in (('seed1', 'data_rl/full_dqn_p2_seed1.jsonl'),
                   ('seed2', 'data_rl/full_dqn_p2_seed2.jsonl')):
        out.append(f"\n## [P2 {sl}] 逐代机制量（cfg hash 见 meta；rec：ep20/40/60/80/100/120）")
        with open(fn, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                if 'rec' in d:
                    r = d['rec']
                    out.append(
                        f"  ep{r['epoch']:>3d}: loss={r.get('loss')} relΔθ={r.get('rel_shift')} "
                        f"熵nat={r.get('entropy_nat')} KL={r.get('kl_init')} "
                        f"Qspan_syn={r.get('q_span_syn')} Qmean_syn={r.get('q_mean_syn')} "
                        f"ent_norm_in={r.get('ent_norm_in')} "
                        f"ti1实局={r.get('ti1_in_pct')}% ti1/tgt={r.get('ti1_tgt_pct')}% "
                        f"弃牌槽1探针={r.get('d1_syn_pct')}% replay={r.get('replay_size')} "
                        f"eps={r.get('eps')} | {r.get('paired') or ''}")
                elif 'final' in d:
                    fin = d['final']
                    out.append(f"  [内置终评(非判据)] vs ε agent={fin['vs_eps_agent_win'][0]}.{fin['vs_eps_paired_diff']:+}pt "
                               f"CI{fin['vs_eps_diff_ci']} A/A一致={fin['aa_mismatch']}/50")

    # ---- 终评判据（eval_arms natural，本运行内重采样 ε） ----
    out.append("\n## [P2 终评] eval_arms natural agent N=300/seed，vs ε 本运行内重采样（主判据）")
    for sl, sb in (('seed1', 20261127), ('seed2', 20281127)):
        r = load('eval_arms_p2', 'natural', sl)
        rows = r['rows']
        wa = sum(x['win'] for x in rows)
        wb = sum(x['win_b_eps'] for x in rows)
        c10 = sum(1 for x in rows if x['win'] == 1 and x['win_b_eps'] == 0)
        c01 = sum(1 for x in rows if x['win'] == 0 and x['win_b_eps'] == 1)
        c11 = sum(1 for x in rows if x['win'] == 1 and x['win_b_eps'] == 1)
        c00 = len(rows) - c10 - c01 - c11
        diffs = [x['win'] - x['win_b_eps'] for x in rows]
        rng = random.Random(4242)
        bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs)
                    for _ in range(4000))
        point = 100.0 * (c10 - c01) / len(rows)
        ci = [100.0 * bs[100], 100.0 * bs[3900]]
        me = mcnemar_p(c10, c01)
        runid = f"eval_arms_p2_natural_{sl}_seedbase{sb}"
        out.append(
            f"  [{sl}] seedbase={sb} A胜={100.0*wa/len(rows):.1f}% "
            f"B胜(ε)={100.0*wb/len(rows):.1f}% | 配对差 {point:+.1f}pt "
            f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] | 2×2(AA={c11},AB={c10},BA={c01},BB={c00}) "
            f"McNemar={me:.3e} | ε扰动实际={r['eps_perturb_actual']}次 run_id={runid} "
            f"| 主判据(CI下界>0)={'成立' if ci[0] > 0 else '未达'}")
    text = "\n".join(out)
    with open('data_rl/p2_result.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()