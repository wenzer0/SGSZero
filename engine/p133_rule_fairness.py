# -*- coding: utf-8 -*-
"""
engine/p133_rule_fairness.py —— 规则层公平性诊断（不训练、不改 AI 参数）

目的：确认自建规则引擎里，主忠方（1 主 + 忠）对反贼方的胜率是否被**规则结构**压死。
     双方始终 RuleAI（不改 AI 策略），**每次只改一个规则量**，各 200 局同批 seed。

四臂：
  基线：4 人 1主+1忠+2反，主公 4 血（复现 fan ≈ 95%）
  A：主公初始血量 4 → 6（+2）
  B：身份配比 1主+2忠+1反（反贼减为 1）
  C：去掉忠臣 → 1主+3反（对照：少一个队友是否更糟）

判据（写死）：
  某臂把 fan 胜率拉进 0.3..0.7 → 「封顶来自规则参数而非游戏本体」
  所有臂 fan 仍 >0.85 → 「对局结构对主忠方压倒性不利，是规则实现问题」

用法：
  .venv/Scripts/python.exe engine/p133_rule_fairness.py --games 200
"""
import argparse
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.ai import RuleAI


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def paired_wald(b, c, n, z=1.96):
    if n <= 0:
        return 0.0, [0.0, 0.0], 1.0
    from math import comb
    diff = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / n)) / n
    m = b + c
    p = 1.0 if m == 0 else min(1.0, sum(comb(m, i) for i in range(0, min(b, c) + 1)) * 2 / (2 ** m))
    return diff, [diff - z * se, diff + z * se], p


def run_arm(seeds, idents, zhu_hp_bonus, max_rounds=40):
    rows = []
    for s in seeds:
        g = new_game(s, len(idents), deck_kind='full', idents=idents, zhu_hp_bonus=zhu_hp_bonus)
        g.strat = RuleAI(rng=random.Random(s))
        g.phaseLoop(max_rounds=max_rounds)
        if not g.over:
            g.check_result()
        rows.append({'seed': s, 'winner': g.winner, 'stall': g.stall})
    return rows


def summ(rows):
    n = len(rows)
    zw = sum(1 for r in rows if r['winner'] == 'zhu')
    fw = sum(1 for r in rows if r['winner'] == 'fan')
    pz, zlo, zhi = wilson(zw, n)
    pf, flo, fhi = wilson(fw, n)
    return {'n': n, 'zhu': {'won': zw, 'winRate': pz, 'ci': [zlo, zhi]},
            'fan': {'won': fw, 'winRate': pf, 'ci': [flo, fhi]},
            'detail': rows}


def pair_vs_base(base, arm):
    """按 seed 配对：zhu 方胜（base vs arm）"""
    b = {r['seed']: r['winner'] for r in base['detail']}
    a = {r['seed']: r['winner'] for r in arm['detail']}
    onlyA = onlyB = n = 0
    for s in b:
        if s not in a:
            continue
        n += 1
        bw = (b[s] == 'zhu')
        aw = (a[s] == 'zhu')
        if bw and not aw:
            onlyB += 1
        elif aw and not bw:
            onlyA += 1
    d, ci, p = paired_wald(onlyA, onlyB, n)
    return {'n': n, 'baseZhuWin': onlyB, 'armZhuWin': onlyA,
            'diff': d, 'ci': ci, 'mcnemarP': p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    ARMS = {
        'baseline': {'idents': ['zhu', 'zhong', 'fan', 'fan'], 'hp': 0,
                     'desc': '4人 1主+1忠+2反，主公 4 血（基线）'},
        'A_zhu_hp6': {'idents': ['zhu', 'zhong', 'fan', 'fan'], 'hp': 2,
                      'desc': '主公初血 4 → 6（仅改主公血量）'},
        'B_1zhu2zhong1fan': {'idents': ['zhu', 'zhong', 'zhong', 'fan'], 'hp': 0,
                             'desc': '身份配比 1主+2忠+1反（反贼减为 1）'},
        'C_1zhu3fan': {'idents': ['zhu', 'fan', 'fan', 'fan'], 'hp': 0,
                       'desc': '去掉忠臣 → 1主+3反（对照：少一个队友）'},
    }
    results = {}
    for name, cfg in ARMS.items():
        rows = run_arm(seeds, cfg['idents'], cfg['hp'], args.max_rounds)
        S = summ(rows)
        S['config'] = {'idents': cfg['idents'], 'zhuHpBonus': cfg['hp'], 'desc': cfg['desc']}
        results[name] = S
        print(f"[{name}] {cfg['desc']} → zhu {S['zhu']['won']}/{S['n']}={S['zhu']['winRate']:.3f} "
              f"fan {S['fan']['won']}/{S['n']}={S['fan']['winRate']:.3f} "
              f"(fan CI {S['fan']['ci'][0]:.3f}..{S['fan']['ci'][1]:.3f})", flush=True)

    pairs = {}
    for name in ('A_zhu_hp6', 'B_1zhu2zhong1fan', 'C_1zhu3fan'):
        pairs[f'baseline_vs_{name}'] = pair_vs_base(results['baseline'], results[name])
        pv = pairs[f'baseline_vs_{name}']
        print(f"  base vs {name}: n={pv['n']} baseZhuWin={pv['baseZhuWin']} {name}ZhuWin={pv['armZhuWin']} "
              f"diff={pv['diff']*100:+.1f}pt CI {pv['ci'][0]*100:+.1f}..{pv['ci'][1]*100:+.1f} p={pv['mcnemarP']:.4f}")

    # 判据
    fan_rates = {k: v['fan']['winRate'] for k, v in results.items()}
    rescued = {k: r for k, r in fan_rates.items() if k != 'baseline' and 0.3 <= r <= 0.7}
    all_high = all(r > 0.85 for k, r in fan_rates.items() if k != 'baseline')
    verdict = ('封顶来自规则参数而非游戏本体（臂 %s 把 fan 拉进 0.3..0.7）' % ','.join(rescued)
               if rescued else
               ('所有臂 fan 仍 >0.85 → 对局结构对主忠方压倒性不利，是规则实现问题' if all_high
                else '部分臂改变但未进 0.3..0.7 区间，需人工判断'))
    print(f'\n判定：{verdict}')

    out = {'config': {'games': args.games, 'seedStart': args.seed_start,
                      'carrier': 'fullrule_gym（双方 RuleAI，未改 AI 参数）',
                      'arms': {k: v['config'] for k, v in results.items()},
                      'pairStat': 'McNemar 精确 + 配对 Wald CI'},
           'arms': {k: {kk: vv for kk, vv in v.items() if kk != 'detail'} for k, v in results.items()},
           'pairs': pairs, 'fanRates': fan_rates, 'verdict': verdict,
           'detail': {k: v['detail'] for k, v in results.items()}}
    with open(os.path.join(args.out, 'p133_rule_fairness.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p133_rule_fairness.json')


if __name__ == '__main__':
    main()
