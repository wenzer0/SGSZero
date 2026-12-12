# -*- coding: utf-8 -*-
"""
engine/p125_cdp_stability.py —— 真引擎单连接长时对局的 CDP 稳定性门禁

只做一件事：把 CDP 稳定性修到可复现门禁（不训练、不下训练结论）。

策略（组合）：
  1) **短连接**：每局新建 WebSocket 连接（避免长连接超时）
  2) **重连兜底**：单局内 WebSocketTimeoutException → 重建连接并重试该 seed（最多 2 次）
  3) **心跳**：每 5 次驱动循环发一次轻量 Runtime.evaluate（保活）

门禁判据（30 局，seed 950000..，单座 vs L2 RuleAI，doudizhu_mode=normal）：
  ① 起局率 ≥0.9
  ② 完成率（有 victory）≥0.85
  ③ 零未捕获崩溃
  ④ 每局 detail（seed/started/done/victory/injs/sec）落盘

用法：
  .venv/Scripts/python.exe engine/p125_cdp_stability.py --games 30
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import websocket

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.p124_bc_rl import (
    CDP, reset_game, make_hook, weights_to_js, vocab_to_js,
    load_dataset, bc_train, AUTO_FN, SNAP_FN, PROOF_FN,
)


def play_one(port, seed, wjs, vjs, max_sec=200, retries=2):
    """短连接 + 重连兜底：每局新建 CDP 连接；超时则重建重试该 seed。"""
    last_err = None
    for attempt in range(retries + 1):
        cdp = None
        try:
            cdp = CDP(port).connect()
            t0 = time.time()
            r = reset_game(cdp, seed)
            if not r.get('ok'):
                return {'seed': seed, 'started': False, 'done': False, 'victory': None,
                        'reason': r.get('reason'), 'injs': 0, 'sec': round(time.time() - t0, 1),
                        'attempt': attempt + 1}
            cdp.evl(make_hook(wjs, vjs, explore=False))
            cdp.evl(AUTO_FN)
            over = False
            last_uc = 0
            last_change = 0
            for k in range(320):
                if time.time() - t0 > max_sec:
                    break
                time.sleep(0.7)
                if k % 5 == 0:
                    cdp.evl("'hb'")          # 心跳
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
                elif k - last_change >= 60 and k > 8:
                    break
            proof = {}
            try:
                proof = json.loads(cdp.evl(PROOF_FN))
            except Exception:
                pass
            bstat = {}
            try:
                bstat = json.loads(cdp.evl("(function(){try{var q=window.__nnB;return JSON.stringify({injs:q.injs})}catch(e){return '{}'}})()"))
            except Exception:
                pass
            oa = proof.get('overArg')
            vic = True if oa == 'win' else (False if oa == 'lose' else None)
            return {'seed': seed, 'started': True, 'done': over, 'victory': vic,
                    'overArg': oa, 'identity': proof.get('identity'),
                    'injs': bstat.get('injs', 0), 'sec': round(time.time() - t0, 1),
                    'attempt': attempt + 1, 'reason': None}
        except websocket.WebSocketTimeoutException as e:
            last_err = 'WebSocketTimeout'
            if cdp:
                cdp.close()
            time.sleep(2.0)
            continue
        except Exception as e:
            last_err = f'{type(e).__name__}: {str(e)[:80]}'
            if cdp:
                cdp.close()
            time.sleep(2.0)
            continue
        finally:
            if cdp:
                try:
                    cdp.close()
                except Exception:
                    pass
    return {'seed': seed, 'started': False, 'done': False, 'victory': None,
            'reason': last_err, 'injs': 0, 'sec': 0, 'attempt': retries + 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--seed-start', type=int, default=950000, dest='seed_start')
    ap.add_argument('--cdp-port', type=int, default=9222, dest='cdp_port')
    ap.add_argument('--bc-samples', type=int, default=30000, dest='bc_samples')
    ap.add_argument('--bc-epochs', type=int, default=120, dest='bc_epochs')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)

    print('[bc] 训练 BC 权重（门禁用策略）...', flush=True)
    recs = load_dataset(args.bc_samples)
    from src.tok.tokenizer import Tokenizer
    tok = Tokenizer.build(recs[:3000])
    bc = bc_train(recs, tok, epochs=args.bc_epochs)
    wjs = weights_to_js(bc, bc['V'], bc['K'])
    vjs = vocab_to_js(bc)
    print(f"[bc] acc={bc['acc']:.4f} V={bc['V']} K={bc['K']}", flush=True)

    rows = []
    crashes = 0
    t0 = time.time()
    for i in range(args.games):
        seed = args.seed_start + i
        row = play_one(args.cdp_port, seed, wjs, vjs)
        if row.get('reason') and not row.get('started'):
            crashes += 1
        rows.append(row)
        print(f"[{i+1}/{args.games}] seed={seed} started={row['started']} done={row['done']} "
              f"vic={row['victory']} inj={row.get('injs')} {row.get('sec')}s "
              f"attempt={row.get('attempt')} {row.get('reason') or ''}", flush=True)

    n = len(rows)
    started = sum(1 for r in rows if r.get('started'))
    with_vic = sum(1 for r in rows if r.get('victory') is not None)
    won = sum(1 for r in rows if r.get('victory') is True)
    crash_rows = [r for r in rows if (not r.get('started')) and r.get('reason')]
    gate = {
        'startRate': started / max(1, n),
        'completionRate': with_vic / max(1, n),
        'uncaughtCrashes': len(crash_rows),
        'detailCount': len(rows),
    }
    ok = (gate['startRate'] >= 0.9 and gate['completionRate'] >= 0.85
          and gate['uncaughtCrashes'] == 0 and gate['detailCount'] == n)
    print('\n===== CDP 稳定性门禁 =====')
    print(f"起局率={gate['startRate']:.3f} (需≥0.9)")
    print(f"完成率(有 victory)={gate['completionRate']:.3f} (需≥0.85)")
    print(f"未捕获崩溃={gate['uncaughtCrashes']} (需 0)")
    print(f"detail 条数={gate['detailCount']}/{n}")
    print(f"胜 {won}/{with_vic}  总耗时 {time.time()-t0:.0f}s")
    print(f"门禁: {'通过' if ok else '未通过'}")
    out = {'config': {'games': n, 'seedStart': args.seed_start, 'mode': 'doudizhu + doudizhu_mode=normal',
                      'opponents': 'L2 RuleAI', 'strategy': f'BC bag({bc["V"]}) 线性 k={bc["K"]} acc={bc["acc"]:.4f}',
                      'cdpStrategy': '短连接(每局新建) + 重连兜底(单局最多重试2次) + 心跳(每5循环)',
                      'maxSecPerGame': 200},
           'gate': gate, 'pass': ok, 'won': won, 'withVictory': with_vic,
           'detail': rows}
    with open(os.path.join(args.out, 'p125_cdp_stability.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p125_cdp_stability.json')


if __name__ == '__main__':
    main()
