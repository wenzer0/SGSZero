# -*- coding: utf-8 -*-
"""
engine/p134_combo_balance.py —— 定向组合臂 B+A（只做一次，有界）

依据（P133 剂量-反应）：
  反贼数 1/2/3 → fan 0.720 / 0.975 / 1.000；B 臂（1主2忠1反）离 0.7 仅差 0.02；
  A 臂（主公 6 血）fan 0.975→0.910 显著（+6.5pt）。沿同一条曲线叠加两个**已验证有效**的旋钮。

配置：**1主 + 2忠 + 1反，主公初血 4 → 6**（B 的身份配比 + A 的主公加血）；其余规则与 AI 参数全冻结。
同批 seed 900000..900199，200 局，双方 RuleAI（不改 AI 参数），rng 统一 Random(seed)（认领137）。

落盘：
  - 阵营胜率 + Wilson CI
  - 与 B 臂、baseline 的同批 seed 配对（McNemar 精确 + 配对 Wald SE=sqrt((b+c)-(b-c)^2/n)/n）
  - **detail 存每局 identity + players 阵营身份级字段**（补 P133 缺口）

判据（写死）：
  fan 进 0.3..0.7 → 找到公平评测配置（附身份级拆分，确认忠臣/主公非零贡献）
  fan 仍 >0.8 → 规则参数搜索未能产生公平底座，停止
  0.7..0.8 → 如实报数交回，不自行微调

用法：
  .venv/Scripts/python.exe engine/p134_combo_balance.py --games 200
"""
import argparse
import json
import math
import os
import random
import sys
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.ai import RuleAI

COMBO_IDENTS = ['zhu', 'zhong', 'zhong', 'fan']
COMBO_HP_BONUS = 2   # 主公 4 → 6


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
    diff = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / n)) / n
    m = b + c
    p = 1.0 if m == 0 else min(1.0, sum(comb(m, i) for i in range(0, min(b, c) + 1)) * 2 / (2 ** m))
    return diff, [diff - z * se, diff + z * se], p


def run_combo(seeds, max_rounds=40):
    rows = []
    for s in seeds:
        g = new_game(s, len(COMBO_IDENTS), deck_kind='full', idents=COMBO_IDENTS,
                     zhu_hp_bonus=COMBO_HP_BONUS)
        g.strat = RuleAI(rng=random.Random(s))   # 认领137 统一 rng
        g.phaseLoop(max_rounds=max_rounds)
        if not g.over:
            g.check_result()
        players = []
        for p in g.players:
            players.append({'name': p.name, 'identity': p.identity, 'seat': p.seat,
                            'camp': 'zhu' if p.identity in ('zhu', 'zhong') else 'fan',
                            'alive': p.isAlive(), 'hp': p.hp, 'maxHp': p.maxHp})
        rows.append({'seed': s, 'winner': g.winner, 'stall': g.stall,
                     'rounds': g.roundNumber, 'players': players})
    return rows


def summ(rows):
    n = len(rows)
    zw = sum(1 for r in rows if r['winner'] == 'zhu')
    fw = sum(1 for r in rows if r['winner'] == 'fan')
    pz, zlo, zhi = wilson(zw, n)
    pf, flo, fhi = wilson(fw, n)
    res = {'n': n, 'camp': {'zhu': {'won': zw, 'winRate': pz, 'ci': [zlo, zhi]},
                            'fan': {'won': fw, 'winRate': pf, 'ci': [flo, fhi]}},
           'ident': {}}
    for key in ('zhu', 'zhong', 'fan'):
        sub = [(r, p) for r in rows for p in r['players'] if p['identity'] == key]
        tot = len(sub)
        if tot == 0:
            res['ident'][key] = {'n': 0}
            continue
        camp_win = sum(1 for r, p in sub if r['winner'] == p['camp'])
        alive = sum(1 for r, p in sub if p['alive'])
        pr, lo, hi = wilson(camp_win, tot)
        res['ident'][key] = {'n': tot, 'campWin': camp_win, 'campWinRate': pr,
                             'ci': [lo, hi], 'aliveRate': alive / tot}
    return res


def pair_seeds(subj, other, other_name):
    """subj vs other：zhu 方胜配对（同 seed）"""
    a = {r['seed']: r['winner'] for r in subj['detail']}
    b = {r['seed']: r['winner'] for r in other['detail']}
    onlyS = onlyO = n = 0
    for s in a:
        if s not in b:
            continue
        n += 1
        sw = (a[s] == 'zhu')
        ow = (b[s] == 'zhu')
        if sw and not ow:
            onlyS += 1
        elif ow and not sw:
            onlyO += 1
    d, ci, p = paired_wald(onlyS, onlyO, n)
    return {'vs': other_name, 'n': n, 'subjZhuWin': onlyS, 'otherZhuWin': onlyO,
            'diff': d, 'ci': ci, 'mcnemarP': p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--p133', default=os.path.join(ROOT, 'engine', 'output', 'p133_rule_fairness.json'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    rows = run_combo(seeds, args.max_rounds)
    S = summ(rows)
    print('===== B+A 组合臂（1主+2忠+1反，主公 6 血）=====')
    for k in ('zhu', 'fan'):
        c = S['camp'][k]
        print(f"阵营 {k}: {c['won']}/{S['n']} = {c['winRate']:.3f} CI {c['ci'][0]:.3f}..{c['ci'][1]:.3f}")
    for k in ('zhu', 'zhong', 'fan'):
        i = S['ident'][k]
        if i['n']:
            print(f"身份 {k}: n={i['n']} 阵营胜 {i['campWin']}/{i['n']} = {i['campWinRate']:.3f} "
                  f"CI {i['ci'][0]:.3f}..{i['ci'][1]:.3f} 存活率 {i['aliveRate']:.3f}")
    print(f"stall: {sum(1 for r in rows if r['stall'])}/{len(rows)}")

    # 与 P133 的 baseline / B 臂配对（读 P133 detail 的 seed/winner）
    pairs = {}
    try:
        p133 = json.load(open(args.p133, encoding='utf-8'))
        for key, label in (('baseline', 'P133_baseline(1主1忠2反,4血)'),
                           ('B_1zhu2zhong1fan', 'P133_B(1主2忠1反,4血)')):
            other = {'detail': p133['detail'][key]}
            pairs[label] = pair_seeds({'detail': rows}, other, label)
            v = pairs[label]
            print(f"  vs {label}: n={v['n']} 组合臂zhu胜={v['subjZhuWin']} 该臂zhu胜={v['otherZhuWin']} "
                  f"diff={v['diff']*100:+.1f}pt CI {v['ci'][0]*100:+.1f}..{v['ci'][1]*100:+.1f} p={v['mcnemarP']:.4f}")
    except Exception as e:
        print('P133 pair skipped:', e)

    fr = S['camp']['fan']['winRate']
    if 0.3 <= fr <= 0.7:
        verdict = '找到公平评测配置（fan 进 0.3..0.7）'
    elif fr > 0.8:
        verdict = '规则参数搜索未能产生公平底座（fan 仍 >0.8），停止'
    else:
        verdict = '落在 0.7..0.8，如实报数交回，不自行微调'
    print(f'\n判定：{verdict}')

    out = {'config': {'games': args.games, 'seedStart': args.seed_start,
                      'idents': COMBO_IDENTS, 'zhuHpBonus': COMBO_HP_BONUS,
                      'changedRules': ['反贼人数 2→1（取 B 臂配比）', '主公初血 4→6（取 A 臂加血）'],
                      'carrier': 'fullrule_gym（双方 RuleAI，未改 AI 参数）',
                      'rngPolicy': 'RuleAI(rng=Random(seed))（认领137 统一口径）',
                      'pairStat': 'McNemar 精确 + 配对 Wald CI'},
           'summary': S, 'pairs': pairs, 'verdict': verdict,
           'detail': rows}
    with open(os.path.join(args.out, 'p134_combo_balance.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p134_combo_balance.json')


if __name__ == '__main__':
    main()
