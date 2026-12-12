# -*- coding: utf-8 -*-
"""
engine/p126_rule_baseline.py —— 真引擎同载体 RuleAI 基线（P124 缺失项补测）

目的：在真引擎（doudizhu + doudizhu_mode=normal）上测出
      「seat0 = L2 RuleAI、对手 = L2 RuleAI」的胜率基线，
      替代之前误用的 Python 载体 0.492（载体间不可比）。

做法：
  - 复用 P125 的 CDP 短连接 + 重连兜底 + 心跳管线（不改连接策略）
  - **不装策略 hook**（不写 ai1/ai2/result）→ seat0 由引擎内置规则 AI 决策
  - 只装 game.over 记录器以取胜负（overArg）
  - 同批 seed 950000..950029 共 30 局

判据（复用 P125）：起局率 ≥0.9、完成率（有 victory）≥0.85、零未捕获崩溃、detail=30

用法：
  .venv/Scripts/python.exe engine/p126_rule_baseline.py --games 30
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import websocket

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.p124_bc_rl import CDP, reset_game, AUTO_FN, SNAP_FN

# 只记录胜负，不注入策略
OVER_HOOK_FN = ("(function(){try{"
                "window.__nnR={overArg:null};"
                "if(!game.__nnOverR){var _o=game.over;"
                "game.over=function(a){try{window.__nnR.overArg=(a===true)?'win':((a===false)?'lose':String(a));}catch(e){}"
                "return _o.apply(this,arguments);};game.__nnOverR=true;}"
                "return 'ok';}catch(e){return 'EXC '+e.message}})()")
PROOF_R_FN = ("(function(){try{var g=window.game,st=typeof _status!=='undefined'?_status:null;"
              "var oa=(window.__nnR&&window.__nnR.overArg)||null;"
              "return JSON.stringify({stOver:st?!!st.over:false,overArg:oa,"
              "identity:(g&&g.me)?g.me.identity:null,meChar:(g&&g.me)?(g.me.name1||g.me.name):null})"
              "}catch(e){return 'ERR '+e.message}})()")


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def play_one_rule(port, seed, max_sec=200, retries=2):
    """短连接 + 重连兜底；不注入策略，seat0 由引擎规则 AI 决策。"""
    last_err = None
    for attempt in range(retries + 1):
        cdp = None
        try:
            cdp = CDP(port).connect()
            t0 = time.time()
            r = reset_game(cdp, seed)
            if not r.get('ok'):
                return {'seed': seed, 'started': False, 'done': False, 'victory': None,
                        'identity': None, 'reason': r.get('reason'), 'sec': round(time.time() - t0, 1),
                        'attempt': attempt + 1}
            cdp.evl(OVER_HOOK_FN)
            cdp.evl(AUTO_FN)
            over = False
            last_uc = 0
            last_change = 0
            for k in range(320):
                if time.time() - t0 > max_sec:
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
                elif k - last_change >= 60 and k > 8:
                    break
            proof = {}
            try:
                proof = json.loads(cdp.evl(PROOF_R_FN))
            except Exception:
                pass
            oa = proof.get('overArg')
            vic = True if oa == 'win' else (False if oa == 'lose' else None)
            return {'seed': seed, 'started': True, 'done': over, 'victory': vic,
                    'overArg': oa, 'identity': proof.get('identity'),
                    'sec': round(time.time() - t0, 1), 'attempt': attempt + 1, 'reason': None}
        except websocket.WebSocketTimeoutException:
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
    return {'seed': seed, 'started': False, 'done': False, 'victory': None, 'identity': None,
            'reason': last_err, 'sec': 0, 'attempt': retries + 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--seed-start', type=int, default=950000, dest='seed_start')
    ap.add_argument('--cdp-port', type=int, default=9222, dest='cdp_port')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234); np.random.seed(1234)

    rows = []
    t0 = time.time()
    for i in range(args.games):
        seed = args.seed_start + i
        row = play_one_rule(args.cdp_port, seed)
        rows.append(row)
        print(f"[{i+1}/{args.games}] seed={seed} started={row['started']} done={row['done']} "
              f"vic={row['victory']} id={row.get('identity')} {row.get('sec')}s "
              f"attempt={row.get('attempt')} {row.get('reason') or ''}", flush=True)

    n = len(rows)
    started = sum(1 for r in rows if r.get('started'))
    with_vic = sum(1 for r in rows if r.get('victory') is not None)
    won = sum(1 for r in rows if r.get('victory') is True)
    crashes = sum(1 for r in rows if (not r.get('started')) and r.get('reason'))
    p, lo, hi = wilson(won, with_vic)
    zhu = [r for r in rows if r.get('identity') == 'zhu' and r.get('victory') is not None]
    fan = [r for r in rows if r.get('identity') == 'fan' and r.get('victory') is not None]
    gate = {'startRate': started / max(1, n), 'completionRate': with_vic / max(1, n),
            'uncaughtCrashes': crashes, 'detailCount': n}
    ok = gate['startRate'] >= 0.9 and gate['completionRate'] >= 0.85 and crashes == 0
    print('\n===== 真引擎同载体 RuleAI 基线 =====')
    print(f"胜 {won}/{with_vic} = {p:.3f}  CI95 {lo:.3f}..{hi:.3f}")
    print(f"zhu {sum(1 for r in zhu if r['victory'])}/{len(zhu)}  fan {sum(1 for r in fan if r['victory'])}/{len(fan)}")
    print(f"起局率={gate['startRate']:.3f} 完成率={gate['completionRate']:.3f} 崩溃={crashes} detail={n}")
    print(f"门禁: {'通过' if ok else '未通过'}  总耗时 {time.time()-t0:.0f}s")
    out = {'config': {'games': n, 'seedStart': args.seed_start,
                      'mode': 'doudizhu + doudizhu_mode=normal',
                      'seat0': 'L2 RuleAI（引擎内置，未注入策略 hook）', 'opponents': 'L2 RuleAI',
                      'cdpStrategy': 'P125 短连接 + 重连兜底 + 心跳（不改）'},
           'baseline': {'won': won, 'done': with_vic, 'winRate': p, 'ci': [lo, hi],
                        'zhu': {'n': len(zhu), 'won': sum(1 for r in zhu if r['victory'])},
                        'fan': {'n': len(fan), 'won': sum(1 for r in fan if r['victory'])}},
           'gate': gate, 'pass': ok, 'detail': rows}
    with open(os.path.join(args.out, 'p126_rule_baseline.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p126_rule_baseline.json')


if __name__ == '__main__':
    main()
