# -*- coding: utf-8 -*-
"""
engine/p118_eval_control.py —— P118 对照评估落盘脚本（补 P118 裁定件1）

生成 engine/output/p118_summary.json 的唯一来源：
  - random 臂：同一随机初始化快照（torch seed 1234 的 Actor()）
  - trained 臂：engine/output/p118_actor.pt
  - 两臂同批 seed（900000..）、独立起局、对手=规则 AI、胜负两侧分开记
  - loss 趋势取自 p118_repro.json 的 log

用法：
  .venv/Scripts/python.exe engine/p118_eval_control.py --evals 120 --seed-start 900000
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.p118_douzero_repro import Actor, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'engine', 'output')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evals', type=int, default=120)
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--model', default=os.path.join(OUT, 'p118_actor.pt'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    # 同一随机初始化快照（与 p118_douzero_repro.py 的 seed 一致）
    torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)
    a_rand = Actor()
    args_ns = argparse.Namespace(eval_seed_start=args.seed_start)
    res_rand = evaluate(args_ns, a_rand, games=args.evals, seed_start=args.seed_start)
    print(f"[对照] 随机初始化 actor: {res_rand['won']}/{res_rand['done']} = {res_rand['winRate']:.3f} "
          f"CI {res_rand['ci'][0]:.3f}..{res_rand['ci'][1]:.3f} "
          f"zhu {res_rand['zhu']['won']}/{res_rand['zhu']['n']} fan {res_rand['fan']['won']}/{res_rand['fan']['n']}",
          flush=True)

    a_tr = Actor()
    a_tr.load_state_dict(torch.load(args.model, map_location='cpu'))
    res_tr = evaluate(args_ns, a_tr, games=args.evals, seed_start=args.seed_start)
    print(f"[训练后] actor:      {res_tr['won']}/{res_tr['done']} = {res_tr['winRate']:.3f} "
          f"CI {res_tr['ci'][0]:.3f}..{res_tr['ci'][1]:.3f} "
          f"zhu {res_tr['zhu']['won']}/{res_tr['zhu']['n']} fan {res_tr['fan']['won']}/{res_tr['fan']['n']}",
          flush=True)

    d = json.load(open(os.path.join(OUT, 'p118_repro.json'), encoding='utf-8'))
    L = d['log']
    la = [x['loss_a'] for x in L]; lc = [x['loss_c'] for x in L]
    k = max(2, len(la) // 3)
    summary = {
        'random': res_rand, 'trained': res_tr,
        'diff': res_tr['winRate'] - res_rand['winRate'],
        'lossActor': [sum(la[:k]) / k, sum(la[-k:]) / k],
        'lossCritic': [sum(lc[:k]) / k, sum(lc[-k:]) / k],
        'shape': d['shape'], 'config': d['config'],
        'source': 'engine/p118_eval_control.py',
        'seed': {'start': args.seed_start, 'n': args.evals, 'sameBatch': True},
    }
    with open(os.path.join(OUT, 'p118_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"diff={summary['diff']*100:+.1f}pt  saved p118_summary.json (source=p118_eval_control.py)")


if __name__ == '__main__':
    main()
