# -*- coding: utf-8 -*-
"""Z2 五档 ep120 同一批直接逐局配对矩阵（零训练）。
档：shape(S)/centered(C)/bc(B)/expl(E)/decouple(D)，seed1（同批 20261127）。
全部用 eval_fixed.play 同 seed 双跑 A 臂（各自 ckpt 主公主掌 tgs0），
两两配对。重点：R3(decouple) 2.3/2.7% vs 其余档——直接配对判定
「未检出差异」还是「变差」。
"""
import itertools, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, N_ACTIONS
from eval_fixed import play

N = 300
sb = 20261127
CK = {
    'S': 'data_rl/full_dqn_shaping_seed1.jsonl.ep120.pt',
    'C': 'data_rl/full_dqn_centered_seed1.jsonl.ep120.pt',
    'B': 'data_rl/full_dqn_bc_seed1.jsonl.ep120.pt',
    'E': 'data_rl/full_dqn_expl_seed1.jsonl.ep120.pt',
    'D': 'data_rl/full_dqn_decouple_seed1.jsonl.ep120.pt',
}
nets = {}
for k, p in CK.items():
    a = DQN(36, N_ACTIONS)
    a.load_state_dict(torch.load(p, map_location='cpu')['state_dict'])
    nets[k] = a

print(f"[Z2] 五档 ep120 同批直接逐局配对（N={N}, seedbase={sb}）")
for x, y in itertools.combinations('SCBED', 2):
    diffs = []
    wX = wY = 0
    cnt = {'aa': 0, 'ab': 0, 'ba': 0, 'bb': 0}
    for gi in range(N):
        seed = sb * 1000 + gi
        wx, _ = play(nets[x], 'dqn', 'tgs0', seed)
        wy, _ = play(nets[y], 'dqn', 'tgs0', seed)
        xi = 1 if wx == 'zhu' else 0
        yi = 1 if wy == 'zhu' else 0
        wX += xi; wY += yi
        diffs.append(xi - yi)
        cnt[f'{xi}{yi}'] = cnt.get(f'{xi}{yi}', 0) + 1
    b1, c1 = cnt.get('10', 0), cnt.get('01', 0)
    d = (b1 - c1) / N
    rng = random.Random(x + y)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    # McNemar
    n18 = b1 + c1
    p = 0.0
    for k in range(b1, n18 + 1):
        p += math.comb(n18, k) * (0.5 ** n18)
    p = min(1.0, 2.0 * p)
    verdict = ('X>Y' if d > 0 else ('X<Y' if d < 0 else '=0'))
    sig = '显著' if (bs[100] > 0 or bs[3900] < 0) else '不显著'
    print(f"[Z2] {x}-vs-{y}: A({x}) {100*wX/N:.1f}% vs A({y}) {100*wY/N:.1f}% "
          f"点差 {100*d:+.1f}pt CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}] "
          f"McNemar p={p:.2e} 2x2=({cnt['10']},{cnt['01']},{cnt['11']},{cnt['00']}) "
          f"{verdict} {sig}", flush=True)