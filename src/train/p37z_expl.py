# -*- coding: utf-8 -*-
"""P37Z：值头到底解释了多少 G 方差（同批样本同测，取代 holdout R²）。

件A 的 probe 报 R²≈0.01（冻结 BC 编码 + 线性读出），但件B 末代 A std=0.3400
对应「V 解释 G 方差 1−0.34²/0.39²≈24%」——两者差 24 倍，必须同批同测才能比。
本脚本对 BC451(ep0) 与 P37 s1/s2 末代 ckpt，各收集 25 局，在同一批样本上报：
  G std / V std / A=G−V std / 解释比例 1−A²/G²
另报 A 的局内-局间方差分解与 A 与时间步的相关系数（A 里与动作无关的成分）。
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from p37_vh import NetVD, collect_epoch_G
from p21_common import DIM451

OUT = []


def load_bc(seed):
    raw = torch.load(f'data_rl/p21bc451_seed{seed}.pt',
                     map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd = {k: v for k, v in raw.items() if k.startswith('enc.')}
    sd['policy.weight'] = raw['head.weight']
    sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)
    return net


def load_p37(nm):
    ck = f'data_rl/full_dqn_p37_{nm}.jsonl.ep5.pt'
    net = NetVD(DIM451)
    net.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'],
                        strict=False)
    return net


def stats(net, sdb, tag):
    w, g, samples = collect_epoch_G(net, sdb, 0)
    G = np.array([s[4] for s in samples])
    gid = np.array([s[5] for s in samples])
    xs = torch.from_numpy(np.stack([s[0] for s in samples])).float()
    with torch.no_grad():
        V = net(xs, head='value')[:, 0].numpy()
    A = G - V
    expl = 1.0 - (A.var() / G.var())
    gm = {q: G[gid == q].mean() for q in np.unique(gid)}
    between = np.array([gm[q] for q in gid])
    # 时间步（局内序号）
    idx = np.zeros(len(G))
    for q in np.unique(gid):
        m = gid == q
        idx[m] = np.arange(m.sum())
    corr_t = float(np.corrcoef(A, idx)[0, 1]) if A.std() > 0 else 0.0
    OUT.append(f"[{tag}] 局={g} 胜={w} 点={len(G)} | G std={G.std():.4f} "
               f"V std={V.std():.4f} A std={A.std():.4f} "
               f"解释比例={expl*100:.1f}%")
    OUT.append(f"[{tag}] A 局间std={between.std():.4f} "
               f"局内std={float((A-between).std()):.4f} "
               f"corr(A,局内时间步)={corr_t:+.3f}")
    return expl


def main():
    for nm, sdb, seed in (('bc451', 20261127, 1), ('bc451', 20281127, 2)):
        stats(load_bc(seed), sdb, f'{nm}-s{seed} ep0')
    for nm, sdb in (('s1', 20261127), ('s2', 20281127)):
        stats(load_p37(nm), sdb, f'p37-{nm} ep5')
    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p37z_expl.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")


if __name__ == '__main__':
    main()
