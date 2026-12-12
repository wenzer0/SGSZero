# -*- coding: utf-8 -*-
"""杠杆上界离线计算（2026-11-12 用户裁定：纯离线、已落盘数据、不跑对局）。
用 3 人局与 4 人局双遍已落盘逐点 cand_rolls_hp，估计「目标选择的因果杠杆上界」。
① 每点：最好候选 hp 均值−最差候选 hp 均值（守恒：同法回合数不可得——落盘无 rounds）
② P50/P90/P99 + 按组合分层
③ hp 差→胜负上界 pt 数换算
④ 差值>0 占比 与 差值≥3 占比
判据（供用户战略拍板，不放行②）：上界<1pt→换研究对象；≥10pt→真人谱可投；
中间→带数判。"""
import json, os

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

def quant(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0

def mean(v):
    return sum(v) / len(v) if v else 0.0

for tag, files in [
    ('3人局', ['data_rl/m3_tgtcombo_r1.jsonl', 'data_rl/m3_tgtcombo_r2.jsonl']),
    ('4人局', ['data_rl/m3_tgtcombo4_r1.jsonl', 'data_rl/m3_tgtcombo4_r2.jsonl']),
]:
    all_recs = []
    for f in files:
        all_recs.extend(load(f))
    # ① 每点最好−最差候选均值差 + ② 全体分布
    levers = []       # 全点 max-min 均值差
    gt0 = gt3 = 0
    combo_levers = {}
    for r in all_recs:
        cr = r['cand_rolls_hp']
        if len(cr) < 2:
            continue
        cand_means = [mean(c) for c in cr]
        lev = max(cand_means) - min(cand_means)
        levers.append(lev)
        if lev > 0:
            gt0 += 1
        if lev >= 3:
            gt3 += 1
        cid = r['combo_id']
        combo_levers.setdefault(cid, []).append(lev)
    levs = sorted(levers)
    n = len(levs)
    p50 = levs[n // 2]
    p90 = levs[int(n * 0.90)]
    p99 = levs[int(n * 0.99)]
    print(f"===== {tag}（{len(files)} 遍合并，决策点 {n}） =====")
    print(f"① 每点最好vs最差候选 hp 均值差（杠杆）: min={levs[0]:.2f} 中位={p50:.2f} "
          f"P90={p90:.2f} P99={p99:.2f} max={levs[-1]:.2f}")
    # 回合数：落盘无 rounds，标注不可得
    print(f"  [回合数差: 落盘无 rounds 字段 → 本批不可得（不新跑对局）]")
    print(f"④ 差值>0 点占比: {gt0}/{n} = {100*gt0/n:.1f}% | 差值≥3 占比: "
          f"{gt3}/{n} = {100*gt3/n:.1f}%")
    # ② 按组合分层
    cl = sorted(combo_levers.keys())
    c_p50s = [(cid, quant(combo_levers[cid], 0.50), quant(combo_levers[cid], 0.90), len(combo_levers[cid]))
              for cid in cl]
    print(f"② 按组合分层（{len(cl)} 组合）: P50 最小 {min(v[1] for v in c_p50s):.2f} / "
          f"最大 {max(v[1] for v in c_p50s):.2f} | "
          f"P90 最小 {min(v[2] for v in c_p50s):.2f} / 最大 {max(v[2] for v in c_p50s):.2f}")
    print(f"   P50 达标(≥1)组合数: {sum(1 for v in c_p50s if v[1] >= 1)}/{len(cl)} | "
          f"P90 达标(≥1)组合数: {sum(1 for v in c_p50s if v[2] >= 1)}/{len(cl)}")
    # ③ hp 差→胜负上界换算：主公 hp 初始 5（4人局）+1，反 avg 4；hp 差 1 ≈ 胜率 1 个身位
    # 用 M0-P0 实测：7hp 量级对局，1pt hp 差大致对应 ~5-8pt 胜率（保守取 5）
    # 更保守双层：换算 = min(hp差, 4) * 12.5（满身位 4hp → 50pt 胜率上界），
    # 或直接报 hp 差本身 + 保守换算
    pt_upper = min(p90, 4) * 12.5
    print(f"③ hp差→胜负上界换算（保守：1hp≈12.5pt 胜率，满4hp=50pt）: "
          f"P50→{min(p50,4)*12.5:.0f}pt | P90→{pt_upper:.0f}pt | P99→{min(p99,4)*12.5:.0f}pt")
    print()