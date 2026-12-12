# -*- coding: utf-8 -*-
"""P38X：件A 的 R²=0.347 是否被「时间代理」撑起来 + 件B 对照是否只是「零更新」。

X1 特征消融（同一批 400 局规则轨迹、按局 5 折 CV）：
   全 8 特征 / 去掉时间代理(rnd,pile,late) 5 特征 / 只留时间代理 3 特征 / 只留血量手牌 5 特征
   → 若 R² 主要来自 rnd+pile+late，则 0.347 不是「值信息」而是「G 是折扣和、越晚越小」
X2 局内/局间分解：把 G 与预测各自减去所属局均值后的 R²（baseline 真正要解释的部分）
X3 件B 对照的梯度范数：真实 A / 打乱 A / −A 三者同批梯度范数与余弦
   → 若打乱 A 的梯度范数≈0，则「打乱 A 保持 ~51%」只说明「几乎没更新」，
     不能推出「A 无信息」；要分离「方向」与「幅度」必须做 −A 臂
"""
import os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p38_upper import collect_G_pairs, GBDT, GAMMA
from p37_vh import NetVD, collect_epoch_G
from p21_common import DIM451

OUT = []
IDX_TIME = [3, 4, 7]          # rnd, pile, late
IDX_STATE = [0, 1, 2, 5, 6]   # own, enemy, nhand, hp_diff, ratio


def cv_r2_sub(samples, cols, n_folds=5, seed=11, n_trees=150):
    gids = sorted(set(s[0] for s in samples))
    rng = np.random.RandomState(seed)
    rng.shuffle(gids)
    folds = np.array_split(gids, n_folds)
    r2l, r2g = [], []
    for fi in range(n_folds):
        ho = set(folds[fi])
        tr = set(gids) - ho
        Xtr = np.array([s[1][cols] for s in samples if s[0] in tr])
        ytr = np.array([s[2] for s in samples if s[0] in tr])
        Xho = np.array([s[1][cols] for s in samples if s[0] in ho])
        yho = np.array([s[2] for s in samples if s[0] in ho])
        if len(Xtr) < 50 or len(Xho) < 5:
            continue
        A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        pl = np.hstack([Xho, np.ones((len(Xho), 1))]) @ coef
        ss_t = float(((yho - yho.mean()) ** 2).sum())
        r2l.append(1.0 - float(((pl - yho) ** 2).sum()) / ss_t)
        m = GBDT(n_trees=n_trees, depth=2, lr=0.1, rng_seed=fi + 5).fit(Xtr, ytr)
        pg = m.predict(Xho)
        r2g.append(1.0 - float(((pg - yho) ** 2).sum()) / ss_t)
    return float(np.mean(r2l)), float(np.mean(r2g))


def main():
    samples = collect_G_pairs(20261127, 400, 2026)
    G = np.array([s[2] for s in samples])
    gid = np.array([s[0] for s in samples])
    OUT.append(f"[X1 样本] 局=400 点={len(G)} G_std={G.std():.4f} "
               f"均值={G.mean():+.4f}")

    sets = [('全 8 特征', list(range(8))),
            ('去时间代理(rnd,pile,late)', IDX_STATE),
            ('只留时间代理 3 个', IDX_TIME),
            ('只留 rnd', [3]),
            ('只留 pile', [4])]
    for name, cols in sets:
        l, g = cv_r2_sub(samples, cols)
        OUT.append(f"[X1 {name}] 线性 R²={l:+.4f} GBDT R²={g:+.4f}")

    # ---- X2 局内/局间分解（全 8 特征 GBDT，用 4 折训练后的整批预测） ----
    cols = list(range(8))
    gids = sorted(set(s[0] for s in samples))
    rng = np.random.RandomState(11)
    rng.shuffle(gids)
    folds = np.array_split(gids, 5)
    pred = np.zeros(len(samples))
    for fi in range(5):
        ho = set(folds[fi])
        tr = set(gids) - ho
        m = np.array([s[0] in tr for s in samples])
        h = np.array([s[0] in ho for s in samples])
        Xtr = np.array([s[1][cols] for s in samples if s[0] in tr])
        ytr = np.array([s[2] for s in samples if s[0] in tr])
        mod = GBDT(n_trees=150, depth=2, lr=0.1, rng_seed=fi + 5).fit(Xtr, ytr)
        Xho = np.array([s[1][cols] for s in samples if s[0] in ho])
        pred[h] = mod.predict(Xho)
    def r2(a, b):
        ss_t = float(((b - b.mean()) ** 2).sum())
        return 1.0 - float(((a - b) ** 2).sum()) / ss_t if ss_t > 0 else 0.0
    OUT.append(f"[X2 全局] R²={r2(pred, G):+.4f}")
    gmG = np.array([G[gid == q].mean() for q in gid])
    gmP = np.array([pred[gid == q].mean() for q in gid])
    OUT.append(f"[X2 局间(局均值)] R²={r2(gmP, gmG):+.4f} "
               f"局均值 var 占 G var={gmG.var()/G.var()*100:.1f}%")
    OUT.append(f"[X2 局内(减局均值)] R²={r2(pred - gmP, G - gmG):+.4f} "
               f"局内 var 占 G var={(G-gmG).var()/G.var()*100:.1f}%")

    # ---- X3 件B 三臂梯度范数 ----
    net = NetVD(DIM451)
    raw = torch.load('data_rl/p21bc451_seed1.pt',
                     map_location='cpu')['state_dict']
    sd = {k: v for k, v in raw.items() if k.startswith('enc.')}
    sd['policy.weight'] = raw['head.weight']
    sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)
    w, g, samp = collect_epoch_G(net, 20261127, 0)
    idx = random.Random(42).sample(range(len(samp)), 64)
    xs = torch.from_numpy(np.stack([samp[i][0] for i in idx])).float()
    a_sel = torch.tensor([samp[i][1] for i in idx], dtype=torch.long)
    m_b = torch.stack([samp[i][3] for i in idx])[:, :12]
    A0 = torch.tensor([samp[i][4] for i in idx], dtype=torch.float32)
    A0 = (A0 - A0.mean()) / (A0.std() + 1e-8)
    perm = torch.randperm(len(idx))
    for nm, Av in (('真实A', A0), ('打乱A', A0[perm]), ('−A', -A0)):
        net.zero_grad()
        qp = net(xs, head='policy')[:, :12]
        lp = F.log_softmax(qp + m_b, dim=-1)
        lpa = lp.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        loss = -(Av * lpa).mean()
        loss.backward()
        gn = float(torch.sqrt(sum((p.grad ** 2).sum()
                                  for p in net.parameters()
                                  if p.grad is not None)))
        OUT.append(f"[X3 {nm}] loss={float(loss):+.4f} grad_norm={gn:.6f}")
    # 余弦（真实A vs 打乱A 的梯度方向）
    grads = {}
    for nm, Av in (('真实A', A0), ('打乱A', A0[perm]), ('−A', -A0)):
        net.zero_grad()
        qp = net(xs, head='policy')[:, :12]
        lp = F.log_softmax(qp + m_b, dim=-1)
        lpa = lp.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        (-(Av * lpa).mean()).backward()
        grads[nm] = torch.cat([p.grad.flatten() for p in net.parameters()
                               if p.grad is not None]).clone()
    for a, b in (('真实A', '打乱A'), ('真实A', '−A')):
        c = float(F.cosine_similarity(grads[a].unsqueeze(0),
                                      grads[b].unsqueeze(0)))
        OUT.append(f"[X3 cos({a},{b})]={c:+.4f}")

    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p38x_audit.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")


if __name__ == '__main__':
    main()
