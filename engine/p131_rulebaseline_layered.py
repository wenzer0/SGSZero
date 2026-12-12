# -*- coding: utf-8 -*-
"""
engine/p131_rulebaseline_layered.py —— 同载体规则 AI 基线（按身份分层）

载体：engine/fullrule_gym 固定二阵营 3 人局（与 P130 完全相同）
seed：900000..900199（200 局）
三臂（对手全是规则 AI，只换 seat0）：
  R：规则 AI 接管 seat0（引擎内置 RuleAI）
  Z：torch.manual_seed(1234) 后构造的**确定性**未训练 QNet（禁用随机初始化）
  D：加载 P130 的 p130_w1_final.pt

落盘：每臂按身份分层（zhu x/70、fan y/130、整体 x/200）+ 三对同批 seed 配对
      配对统计：McNemar 精确 p + **配对 Wald CI**（SE = sqrt((b+c) − (b−c)²/n)/n）

用法：
  .venv/Scripts/python.exe engine/p131_rulebaseline_layered.py
"""
import argparse
import json
import math
import os
import random
import sys
from math import comb

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.p130_douzero_fullrule import QNet, DQNPolicy


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def paired_wald(b, c, n, z=1.96):
    """b = 前者胜后者负，c = 后者胜前者负；配对 Wald CI。"""
    if n <= 0:
        return 0.0, [0.0, 0.0], 1.0
    diff = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / n)) / n
    m = b + c
    p = 1.0 if m == 0 else min(1.0, sum(comb(m, i) for i in range(0, min(b, c) + 1)) * 2 / (2 ** m))
    return diff, [diff - z * se, diff + z * se], p


def run_arm(arm, seeds, players=3, max_rounds=40, weights=None):
    """arm: 'R' | 'Z' | 'D'"""
    if arm == 'Z':
        torch.manual_seed(1234)
        net = QNet()
        pol = DQNPolicy(rng=random.Random(1234), net=net, target=None,
                        target_seats={0}, explore=False, eps=0.0)
        strat = pol
    elif arm == 'D':
        net = QNet()
        net.load_state_dict(torch.load(weights, map_location='cpu'))
        pol = DQNPolicy(rng=random.Random(1234), net=net, target=None,
                        target_seats={0}, explore=False, eps=0.0)
        strat = pol
    else:
        strat = None   # 用 fullrule_gym 默认：strat=None 时用规则兜底实现

    rows = []
    for s in seeds:
        g = new_game(s, players, deck_kind='full')
        if strat is not None:
            g.strat = strat
        else:
            from engine.ai import RuleAI
            g.strat = RuleAI(rng=random.Random(s))
        g.phaseLoop(max_rounds=max_rounds)
        if not g.over:
            g.check_result()
        me = [p for p in g.players if getattr(p, 'seat', -1) == 0][0]
        ident = me.identity
        won = (g.winner == ident) if g.winner is not None else None
        rows.append({'seed': s, 'identity': ident, 'winner': g.winner, 'won': won})
    return rows


def summ(rows):
    out = {'games': len(rows), 'detail': rows}
    for key in ('zhu', 'fan'):
        sub = [r for r in rows if r['identity'] == key and r['won'] is not None]
        w = sum(1 for r in sub if r['won'])
        p, lo, hi = wilson(w, len(sub))
        out[key] = {'n': len(sub), 'won': w, 'winRate': p, 'ci': [lo, hi]}
    allv = [r for r in rows if r['won'] is not None]
    w = sum(1 for r in allv if r['won'])
    p, lo, hi = wilson(w, len(allv))
    out['all'] = {'n': len(allv), 'won': w, 'winRate': p, 'ci': [lo, hi]}
    return out


def pair(A, B, name):
    """A vs B 同批 seed 配对（整体 / fan 位 / zhu 位）"""
    ma = {r['seed']: r for r in A['detail']}
    mb = {r['seed']: r for r in B['detail']}
    res = {}
    for layer in ('all', 'fan', 'zhu'):
        b_cnt = c_cnt = 0
        n = 0
        for s in ma:
            if s not in mb:
                continue
            a, bb = ma[s], mb[s]
            if a['won'] is None or bb['won'] is None:
                continue
            if layer != 'all' and a['identity'] != layer:
                continue
            n += 1
            if a['won'] and not bb['won']:
                b_cnt += 1
            elif bb['won'] and not a['won']:
                c_cnt += 1
        d, ci, p = paired_wald(b_cnt, c_cnt, n)
        res[layer] = {'n': n, 'aOnlyWin': b_cnt, 'bOnlyWin': c_cnt,
                      'diff': d, 'ci': ci, 'mcnemarP': p}
    return {name: res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--players', type=int, default=3)
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--weights', default=os.path.join(ROOT, 'engine', 'output', 'p130_w1_final.pt'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    arms = {}
    for arm in ('R', 'Z', 'D'):
        rows = run_arm(arm, seeds, args.players, args.max_rounds, args.weights)
        arms[arm] = summ(rows)
        A = arms[arm]
        print(f"[{arm}] all {A['all']['won']}/{A['all']['n']} = {A['all']['winRate']:.3f} "
              f"| zhu {A['zhu']['won']}/{A['zhu']['n']} | fan {A['fan']['won']}/{A['fan']['n']} = {A['fan']['winRate']:.3f}",
              flush=True)

    pairs = {}
    pairs.update(pair(arms['R'], arms['Z'], 'RvsZ'))
    pairs.update(pair(arms['R'], arms['D'], 'RvsD'))
    pairs.update(pair(arms['D'], arms['Z'], 'DvsZ'))

    print('\n===== 三对配对（整体 / fan 位 / zhu 位）=====')
    for k, v in pairs.items():
        for layer in ('all', 'fan', 'zhu'):
            x = v[layer]
            print(f"{k} [{layer}] n={x['n']} A独胜={x['aOnlyWin']} B独胜={x['bOnlyWin']} "
                  f"diff={x['diff']*100:+.1f}pt CI {x['ci'][0]*100:+.1f}..{x['ci'][1]*100:+.1f} p={x['mcnemarP']:.4f}")

    out = {'config': {'seedStart': args.seed_start, 'games': args.games, 'players': args.players,
                      'maxRounds': args.max_rounds, 'carrier': 'fullrule_gym 固定二阵营 3 人局',
                      'arms': {'R': 'seat0=RuleAI', 'Z': 'seat0=确定性未训练 QNet(seed=1234)',
                               'D': f'seat0=DQN 权重 {os.path.basename(args.weights)}'},
                      'pairStat': 'McNemar 精确 + 配对 Wald CI（SE=sqrt((b+c)-(b-c)^2/n)/n）'},
           'arms': arms, 'pairs': pairs}
    with open(os.path.join(args.out, 'p131_rulebaseline_layered.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p131_rulebaseline_layered.json')


if __name__ == '__main__':
    main()
