# -*- coding: utf-8 -*-
"""P37X：件A 的判据审计（把关方复核，只读，不改 P37 结果）。

核心问题：件A 报 holdout R²=−0.090/−0.248，交付判为「451 维特征不足」。
但 G 在局内高度自相关（G_i = r_i + γG_{i+1}），holdout 的**有效样本数≈局数（8）**，
不是决策点数（~250）。所以负 R² 可能只是「有效样本太少」，不是「特征不足」。

本脚本做两件事把两个假设分开：
  X1 方差分解：G 的「局间方差」vs「局内方差」→ 定出 A std 的理论下界
  X2 局数梯度：N ∈ {25,100,400} 局，同一 probe（冻结 enc、只训 value、按局 70/30）
     → 若 holdout R² 随 N 上升 → 样本不足；若恒定 ≤0 → 特征不足
另报「局内 R²」（G 与 V 各自减去所属局均值后的 R²），这是 baseline 真正要解释的部分。
"""
import os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p37_vh import NetVD, collect_epoch_G, LR, BATCH, PROBE_STEPS
from p21_common import DIM451

OUT = []


def load_bc(seed=1):
    raw = torch.load(f'data_rl/p21bc451_seed{seed}.pt',
                     map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd = {k: v for k, v in raw.items() if k.startswith('enc.')}
    sd['policy.weight'] = raw['head.weight']
    sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)
    return net


def r2(V, G):
    ss_res = float(((V - G) ** 2).sum())
    ss_tot = float(((G - G.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def centered(V, G, gid):
    Vc = np.empty_like(V)
    Gc = np.empty_like(G)
    for g in np.unique(gid):
        m = gid == g
        Vc[m] = V[m] - V[m].mean()
        Gc[m] = G[m] - G[m].mean()
    return Vc, Gc


def collect(n_games, sdb=20261127):
    """收集 n_games 局（改 GPE 后调 collect_epoch_G）。"""
    import p37_vh
    old = p37_vh.GPE
    p37_vh.GPE = n_games
    net = load_bc(1)
    w, g, samples = collect_epoch_G(net, sdb, 0)
    p37_vh.GPE = old
    return net, w, g, samples


def probe(net, samples, seedbase, steps=PROBE_STEPS):
    for name, p in net.named_parameters():
        p.requires_grad = name.startswith('value')
    gids = sorted(set(s[5] for s in samples))
    rng = random.Random(seedbase % 1000)
    rng.shuffle(gids)
    k = max(1, int(len(gids) * 0.7))
    tr_g, ho_g = set(gids[:k]), set(gids[k:])
    tr = [(s[0], s[4]) for s in samples if s[5] in tr_g]
    ho = [(s[0], s[4]) for s in samples if s[5] in ho_g]
    opt = torch.optim.Adam(
        [p for n, p in net.named_parameters() if n.startswith('value')],
        lr=LR)
    for _ in range(steps):
        idx = rng.sample(range(len(tr)), min(BATCH, len(tr)))
        xs = torch.from_numpy(np.stack([tr[i][0] for i in idx])).float()
        Gt = torch.tensor([tr[i][1] for i in idx], dtype=torch.float32)
        lv = F.smooth_l1_loss(net(xs, head='value')[:, 0], Gt)
        opt.zero_grad()
        lv.backward()
        opt.step()
    def ev(sub):
        if not sub:
            return None
        xs = torch.from_numpy(np.stack([s[0] for s in sub])).float()
        with torch.no_grad():
            return net(xs, head='value')[:, 0].numpy(), \
                np.array([s[1] for s in sub])
    rtr, rho = ev(tr), ev(ho)
    return {'n_games_tr': len(tr_g), 'n_games_ho': len(ho_g),
            'n_tr': len(tr), 'n_ho': len(ho),
            'r2_tr': r2(*rtr), 'r2_ho': r2(*rho)}


def main():
    # ---------- X1：方差分解（25 局，BC451-s1） ----------
    net, w, g, samples = collect(25)
    G = np.array([s[4] for s in samples])
    gid = np.array([s[5] for s in samples])
    gm = {gg: G[gid == gg].mean() for gg in np.unique(gid)}
    between = np.array([gm[gg] for gg in gid])
    resid = G - between
    OUT.append(f"[X1 25 局] 局数={g} 胜={w} 决策点={len(G)}")
    OUT.append(f"[X1 G] std={G.std():.4f} 均值={G.mean():+.4f}")
    OUT.append(f"[X1 局间分量] std={between.std():.4f} 占比="
               f"{between.var()/G.var()*100:.1f}%")
    OUT.append(f"[X1 局内残差] std={resid.std():.4f} 占比="
               f"{resid.var()/G.var()*100:.1f}%")
    OUT.append(f"[X1 A std 理论下界] 若 V 完美预测局内结构 → A std ≈ "
               f"{resid.std():.4f}（P37 实测 0.3400/0.3446）")

    # ---------- X2：局数梯度 ----------
    for n in (25, 100, 400):
        net, w, g, samples = collect(n)
        r = probe(net, samples, 20261127)
        Gg = np.array([s[4] for s in samples])
        gg = np.array([s[5] for s in samples])
        xs = torch.from_numpy(np.stack([s[0] for s in samples])).float()
        with torch.no_grad():
            Vv = net(xs, head='value')[:, 0].numpy()
        Vc, Gc = centered(Vv, Gg, gg)
        OUT.append(f"[X2 N={n}] 局={g} 点={len(Gg)} 折={r['n_games_tr']}/"
                   f"{r['n_games_ho']} R²tr={r['r2_tr']:+.3f} "
                   f"R²ho={r['r2_ho']:+.3f} Vstd={Vv.std():.4f} "
                   f"Astd={float((Gg-Vv).std()):.4f} "
                   f"局内R²={r2(Vc,Gc):+.3f}")

    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p37x_audit.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")


if __name__ == '__main__':
    main()
