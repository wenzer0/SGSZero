# -*- coding: utf-8 -*-
"""
engine/p132_balanced_cfg.py —— 均衡身份配置评测任务诊断（不训练）

目的（用户 P132）：3 人 1主2反 的规则基线反贼位 0.969 封顶、主公位 1v2 必输 →
「超越基线」在该任务上不可观测。本档换一个**规则基线不封顶、无身份死区**的配置：
**4 人 1主 + 1忠 + 2反**（固定二阵营：主忠 = zhu 方、2 反 = fan 方；忠臣随主胜，不引入内奸独活）。

只测规则 AI 自对弈（双方 RuleAI，不训练），同批 seed 200 局，按阵营 + 身份分层落盘。

判据（写死）：
  zhu 方与 fan 方阵营胜率都在 0.3..0.7、且无任何身份近 0 胜率（死区）→ 可作评测任务
  止损：任一阵营 >0.8 或 <0.2，或仍有身份近 0 → 如实报数，不自行换第 3 种配置

用法：
  .venv/Scripts/python.exe engine/p132_balanced_cfg.py --games 200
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

IDENT_CFG = ['zhu', 'zhong', 'fan', 'fan']   # 4 人 1主+1忠+2反


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def run_rule_games(seeds, players=4, max_rounds=40):
    rows = []
    for s in seeds:
        g = new_game(s, players, deck_kind='full', idents=IDENT_CFG)
        # 双方均为规则 AI；**统一 rng 口径**：RuleAI 用与 game 同一个 rng 种子（认领137）
        g.strat = RuleAI(rng=random.Random(s))
        g.phaseLoop(max_rounds=max_rounds)
        if not g.over:
            g.check_result()
        # 每局记录：winner 阵营 + 各身份存活/获胜
        per_ident = []
        for p in g.players:
            per_ident.append({'name': p.name, 'identity': p.identity,
                              'alive': p.isAlive(),
                              'camp': 'zhu' if p.identity in ('zhu', 'zhong') else 'fan'})
        won_camp = g.winner   # 'zhu' / 'fan'
        rows.append({'seed': s, 'winner': won_camp, 'stall': g.stall,
                     'rounds': g.roundNumber, 'players': per_ident})
    return rows


def summ(rows):
    n = len(rows)
    zhu_w = sum(1 for r in rows if r['winner'] == 'zhu')
    fan_w = sum(1 for r in rows if r['winner'] == 'fan')
    out = {'games': n,
           'camp': {'zhu': {'won': zhu_w, 'n': n}, 'fan': {'won': fan_w, 'n': n}},
           'ident': {}}
    for key in ('zhu', 'zhong', 'fan'):
        sub = [(r, p) for r in rows for p in r['players'] if p['identity'] == key]
        tot = len(sub)
        if tot == 0:
            out['ident'][key] = {'n': 0}
            continue
        # 该身份的「阵营胜」= 其阵营 win；另记存活率
        camp_win = sum(1 for r, p in sub if r['winner'] == p['camp'])
        alive = sum(1 for r, p in sub if p['alive'])
        p_rate, lo, hi = wilson(camp_win, tot)
        out['ident'][key] = {'n': tot, 'campWin': camp_win, 'campWinRate': p_rate,
                             'ci': [lo, hi], 'aliveRate': alive / tot}
    for k in ('zhu', 'fan'):
        c = out['camp'][k]
        p_rate, lo, hi = wilson(c['won'], c['n'])
        c['winRate'] = p_rate
        c['ci'] = [lo, hi]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    rows = run_rule_games(seeds, players=len(IDENT_CFG), max_rounds=args.max_rounds)
    S = summ(rows)

    print('===== 4 人 1主+1忠+2反 规则 AI 自对弈 =====')
    for k in ('zhu', 'fan'):
        c = S['camp'][k]
        print(f"阵营 {k}: {c['won']}/{c['n']} = {c['winRate']:.3f} CI {c['ci'][0]:.3f}..{c['ci'][1]:.3f}")
    for k in ('zhu', 'zhong', 'fan'):
        i = S['ident'][k]
        if i['n']:
            print(f"身份 {k}: n={i['n']} 阵营胜 {i['campWin']}/{i['n']} = {i['campWinRate']:.3f} "
                  f"CI {i['ci'][0]:.3f}..{i['ci'][1]:.3f} 存活率 {i['aliveRate']:.3f}")
    print(f"stall: {sum(1 for r in rows if r['stall'])}/{len(rows)}")

    # 判据
    zr = S['camp']['zhu']['winRate']
    fr = S['camp']['fan']['winRate']
    ident_rates = {k: S['ident'][k]['campWinRate'] for k in ('zhu', 'zhong', 'fan')
                   if S['ident'][k]['n']}
    min_ident = min(ident_rates.values()) if ident_rates else 0.0
    ok_balance = (0.3 <= zr <= 0.7) and (0.3 <= fr <= 0.7)
    no_dead = min_ident > 0.05
    pass_cfg = ok_balance and no_dead
    print(f"\n判据：阵营均衡(0.3..0.7)={ok_balance}（zhu {zr:.3f} / fan {fr:.3f}）")
    print(f"      无身份死区(最小身份胜率>0.05)={no_dead}（min={min_ident:.3f}）")
    print(f"结论：{'可作评测任务' if pass_cfg else '未通过（如实报数，不再自行换配置）'}")

    out = {'config': {'games': args.games, 'seedStart': args.seed_start, 'players': len(IDENT_CFG),
                      'idents': IDENT_CFG, 'maxRounds': args.max_rounds,
                      'carrier': 'fullrule_gym 固定二阵营（主忠=zhu 方，2反=fan 方，无内奸）',
                      'opponents': '双方均 RuleAI（自对弈，不训练）',
                      'rngPolicy': 'RuleAI(rng=Random(seed)) 与 game 同 seed（认领137 统一口径）'},
           'summary': S, 'criteria': {'campBalanced': ok_balance, 'noDeadZone': no_dead,
                                      'minIdentRate': min_ident, 'pass': pass_cfg},
           'detail': rows}
    with open(os.path.join(args.out, 'p132_balanced_cfg.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p132_balanced_cfg.json')


if __name__ == '__main__':
    main()
