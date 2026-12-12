# -*- coding: utf-8 -*-
"""
engine/p127_unified_compare.py —— 真引擎同载体三臂同协议对照

三臂（同批 seed 950000..950029、同限时 400s、同对手 L2 RuleAI、只换 seat0）：
  R：seat0 = L2 RuleAI（引擎内置，不注入策略 hook）
  C：仅 BC（预训练后不精调）
  B：BC + 在线 RL 精调（训练局数写入 config）

**BC 表示声明（认领135）**：本档使用 **手牌牌名 bag(44)**，不是 P123 的 561-token tokenizer。
理由：P123 tokenizer 为 Python 实现（200+ 行），无法在真引擎页面内实时运行（P124 已因换表示未声明被作废一次）；
bag(44) 与 BC 训练特征同构、页面内可实时计算，且与 P123 的「手牌相关特征」在语义上对齐。

CDP：复用 P125 短连接 + 重连兜底 + 心跳（不改连接策略）。
限时：**400s**（P126 用 200s 导致 RuleAI 臂 9 局无效——RuleAI vs RuleAI 对局偏长，200s 造成选择偏差）。

判据（写死）：
  工程门禁：三臂每臂 起局率≥0.9、完成率(有 victory)≥0.85、未捕获崩溃=0
  任一臂不过 → 「真引擎评测协议仍不稳定，本档不报策略结论」
  全过 → ① R 臂胜率 = 真引擎同载体基线；② C vs R 判 BC；③ B vs R 配对胜率 >0.5 且 CI 下界 >0.5 → 检出超越

用法：
  .venv/Scripts/python.exe engine/p127_unified_compare.py --games 30 --time-limit 400
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import websocket

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.p124_bc_rl import (
    CDP, reset_game, make_hook, weights_to_js, vocab_to_js,
    load_dataset, bc_train, update_weights_rl, play_episode,
    AUTO_FN, SNAP_FN,
)
from engine.p126_rule_baseline import play_one_rule


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def play_bc(port, seed, wjs, vjs, time_limit, explore=False, retries=2):
    """短连接 + 重连兜底；注入 BC/bag 策略 hook。"""
    last_err = None
    for attempt in range(retries + 1):
        cdp = None
        try:
            cdp = CDP(port).connect()
            t0 = time.time()
            r = reset_game(cdp, seed)
            if not r.get('ok'):
                return {'seed': seed, 'started': False, 'done': False, 'victory': None,
                        'identity': None, 'injs': 0, 'sec': round(time.time() - t0, 1),
                        'attempt': attempt + 1, 'reason': r.get('reason')}
            cdp.evl(make_hook(wjs, vjs, explore=explore))
            cdp.evl(AUTO_FN)
            over = False
            last_uc = 0
            last_change = 0
            for k in range(600):
                if time.time() - t0 > time_limit:
                    break
                time.sleep(0.7)
                if k % 5 == 0:
                    cdp.evl("'hb'")
                cdp.evl(AUTO_FN)
                s = cdp.evl(SNAP_FN)
                if not isinstance(s, str) or s.startswith('EXC'):
                    continue
                try:
                    o = json.loads(s)
                except Exception:
                    continue
                if o.get('over'):
                    over = True
                    break
                uc = o.get('uc', 0)
                if uc != last_uc:
                    last_change = k
                    last_uc = uc
                elif k - last_change >= 70 and k > 10:
                    break
            proof = {}
            try:
                proof = json.loads(cdp.evl(
                    "(function(){try{var g=window.game,st=typeof _status!=='undefined'?_status:null;"
                    "var oa=(window.__nnB&&window.__nnB.overArg)||null;return JSON.stringify({stOver:st?!!st.over:false,"
                    "overArg:oa,identity:(g&&g.me)?g.me.identity:null});}catch(e){return 'ERR'}})()"))
            except Exception:
                pass
            bstat = {}
            try:
                bstat = json.loads(cdp.evl("(function(){try{return JSON.stringify({injs:window.__nnB.injs,log:window.__nnB.log.slice(0,80)})}catch(e){return '{}'}})()"))
            except Exception:
                pass
            oa = proof.get('overArg')
            vic = True if oa == 'win' else (False if oa == 'lose' else None)
            return {'seed': seed, 'started': True, 'done': over, 'victory': vic, 'overArg': oa,
                    'identity': proof.get('identity'), 'injs': bstat.get('injs', 0),
                    'log': bstat.get('log', []), 'sec': round(time.time() - t0, 1),
                    'attempt': attempt + 1, 'reason': None}
        except websocket.WebSocketTimeoutException:
            last_err = 'WebSocketTimeout'
            if cdp:
                cdp.close()
            time.sleep(2.0)
        except Exception as e:
            last_err = f'{type(e).__name__}: {str(e)[:80]}'
            if cdp:
                cdp.close()
            time.sleep(2.0)
    return {'seed': seed, 'started': False, 'done': False, 'victory': None, 'identity': None,
            'injs': 0, 'sec': 0, 'attempt': retries + 1, 'reason': last_err}


def summ(rows):
    done = [r for r in rows if r.get('victory') is not None]
    won = sum(1 for r in done if r['victory'])
    p, lo, hi = wilson(won, len(done))
    started = sum(1 for r in rows if r.get('started'))
    crashes = sum(1 for r in rows if (not r.get('started')) and r.get('reason'))
    zhu = [r for r in done if r.get('identity') == 'zhu']
    fan = [r for r in done if r.get('identity') == 'fan']
    return {'games': len(rows), 'started': started, 'startRate': started / max(1, len(rows)),
            'valid': len(done), 'completionRate': len(done) / max(1, len(rows)),
            'won': won, 'winRate': p, 'ci': [lo, hi], 'crashes': crashes,
            'zhu': {'n': len(zhu), 'won': sum(1 for r in zhu if r['victory'])},
            'fan': {'n': len(fan), 'won': sum(1 for r in fan if r['victory'])},
            'detail': rows}


def paired(X, Y):
    """X vs Y 同批 seed：onlyY 为 Y 独胜"""
    a = {r['seed']: r['victory'] for r in X['detail']}
    b = {r['seed']: r['victory'] for r in Y['detail']}
    seeds = [s for s in a if s in b and a[s] is not None and b[s] is not None]
    onlyY = sum(1 for s in seeds if b[s] is True and a[s] is not True)
    onlyX = sum(1 for s in seeds if a[s] is True and b[s] is not True)
    both = sum(1 for s in seeds if a[s] is True and b[s] is True)
    none = sum(1 for s in seeds if a[s] is not True and b[s] is not True)
    n = len(seeds)
    d = (onlyY - onlyX) / max(1, n)
    se = math.sqrt(max(1e-9, d * (1 - d) / max(1, n)) * 2)
    return {'n': n, 'onlyY': onlyY, 'onlyX': onlyX, 'both': both, 'none': none,
            'diff': d, 'ci': [d - 1.96 * se, d + 1.96 * se]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--seed-start', type=int, default=950000, dest='seed_start')
    ap.add_argument('--time-limit', type=int, default=400, dest='time_limit')
    ap.add_argument('--cdp-port', type=int, default=9222, dest='cdp_port')
    ap.add_argument('--bc-samples', type=int, default=30000, dest='bc_samples')
    ap.add_argument('--bc-epochs', type=int, default=120, dest='bc_epochs')
    ap.add_argument('--rl-games', type=int, default=10, dest='rl_games')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)

    print('[bc] 训练 BC 权重...', flush=True)
    recs = load_dataset(args.bc_samples)
    from src.tok.tokenizer import Tokenizer
    tok = Tokenizer.build(recs[:3000])
    bc = bc_train(recs, tok, epochs=args.bc_epochs)
    wjs = weights_to_js(bc, bc['V'], bc['K'])
    vjs = vocab_to_js(bc)
    print(f"[bc] acc={bc['acc']:.4f} V={bc['V']} K={bc['K']}", flush=True)

    seeds = list(range(args.seed_start, args.seed_start + args.games))
    arms = {}

    # ---- R 臂：纯 RuleAI ----
    print('\n===== 臂 R：seat0=RuleAI =====', flush=True)
    rowsR = []
    for i, s in enumerate(seeds):
        row = play_one_rule(args.cdp_port, s, max_sec=args.time_limit)
        rowsR.append(row)
        print(f"[R {i+1}/{len(seeds)}] seed={s} start={row.get('started')} done={row.get('done')} "
              f"vic={row.get('victory')} id={row.get('identity')} {row.get('sec')}s {row.get('reason') or ''}", flush=True)
    arms['R'] = summ(rowsR)

    # ---- C 臂：仅 BC ----
    print('\n===== 臂 C：仅 BC =====', flush=True)
    rowsC = []
    for i, s in enumerate(seeds):
        row = play_bc(args.cdp_port, s, wjs, vjs, args.time_limit, explore=False)
        row.pop('log', None)
        rowsC.append(row)
        print(f"[C {i+1}/{len(seeds)}] seed={s} start={row.get('started')} done={row.get('done')} "
              f"vic={row.get('victory')} inj={row.get('injs')} {row.get('sec')}s {row.get('reason') or ''}", flush=True)
    arms['C'] = summ(rowsC)

    # ---- B 臂：BC + 在线 RL ----
    print(f"\n===== 臂 B：BC + 在线 RL（{args.rl_games} 局精调）=====", flush=True)
    B = {'W': bc['W'].copy(), 'b': bc['b'].copy(), 'classes': bc['classes'],
         'acc': bc['acc'], 'V': bc['V'], 'K': bc['K']}
    traj = []
    for i in range(args.rl_games):
        s = args.seed_start + 5000 + i
        ep = play_bc(args.cdp_port, s, weights_to_js(B, B['V'], B['K']), vjs, args.time_limit, explore=True)
        traj.append(ep)
        print(f"[B train {i+1}/{args.rl_games}] seed={s} start={ep.get('started')} done={ep.get('done')} "
              f"vic={ep.get('victory')} inj={ep.get('injs')} {ep.get('sec')}s", flush=True)
    n_upd = update_weights_rl(B, traj, lr=0.05, baseline=0.0)
    print(f"[B] 在线更新完成：{len(traj)} 局、{n_upd} 次权重更新", flush=True)
    rowsB = []
    for i, s in enumerate(seeds):
        row = play_bc(args.cdp_port, s, weights_to_js(B, B['V'], B['K']), vjs, args.time_limit, explore=False)
        row.pop('log', None)
        rowsB.append(row)
        print(f"[B {i+1}/{len(seeds)}] seed={s} start={row.get('started')} done={row.get('done')} "
              f"vic={row.get('victory')} inj={row.get('injs')} {row.get('sec')}s {row.get('reason') or ''}", flush=True)
    arms['B'] = summ(rowsB)

    P_CR = paired(arms['R'], arms['C'])
    P_BR = paired(arms['R'], arms['B'])
    P_CB = paired(arms['C'], arms['B'])

    # 门禁
    gate = {}
    for k in 'RCB':
        A = arms[k]
        gate[k] = {'startRate': A['startRate'], 'completionRate': A['completionRate'],
                   'crashes': A['crashes'],
                   'pass': A['startRate'] >= 0.9 and A['completionRate'] >= 0.85 and A['crashes'] == 0}
    all_pass = all(v['pass'] for v in gate.values())

    print('\n===== 汇总 =====')
    for k in 'RCB':
        A = arms[k]
        print(f"{k}: 起局 {A['startRate']:.3f} 完成 {A['completionRate']:.3f} 崩溃 {A['crashes']} "
              f"胜 {A['won']}/{A['valid']} = {A['winRate']:.3f} CI {A['ci'][0]:.3f}..{A['ci'][1]:.3f}")
    print(f"R−C(配对) = {P_CR['diff']*100:+.1f}pt [onlyC={P_CR['onlyY']} onlyR={P_CR['onlyX']}]")
    print(f"B−R(配对) = {P_BR['diff']*100:+.1f}pt [onlyB={P_BR['onlyY']} onlyR={P_BR['onlyX']}]")
    print(f"B−C(配对) = {P_CB['diff']*100:+.1f}pt")
    print(f"门禁: {'全过' if all_pass else '有臂未过'}")

    out = {'config': {'games': args.games, 'seedStart': args.seed_start, 'timeLimitSec': args.time_limit,
                      'mode': 'doudizhu + doudizhu_mode=normal', 'opponents': 'L2 RuleAI',
                      'armSeat0': {'R': 'L2 RuleAI（引擎内置）', 'C': 'BC', 'B': 'BC+在线RL'},
                      'rlGames': args.rl_games, 'rlUpdates': n_upd,
                      'bcSamples': args.bc_samples, 'bcEpochs': args.bc_epochs,
                      'bcTrainAcc': bc['acc'],
                      'representation': '手牌牌名 bag(44)（非 P123 561-token tokenizer）',
                      'representationWhy': 'P123 tokenizer 为 Python 实现，无法在真引擎页面内实时运行（P124 已因换表示未声明被作废）；bag(44) 与 BC 训练特征同构且页面内可算',
                      'cdpStrategy': 'P125 短连接 + 重连兜底 + 心跳（不改）'},
           'arms': arms, 'paired': {'RvsC': P_CR, 'BvsR': P_BR, 'CvsB': P_CB},
           'gate': gate, 'gatePass': all_pass}
    with open(os.path.join(args.out, 'p127_unified_compare.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p127_unified_compare.json')


if __name__ == '__main__':
    main()
