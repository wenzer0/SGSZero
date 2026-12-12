# -*- coding: utf-8 -*-
"""P38Y：值头路线的真实收益上限 —— 在「batch 内 z-score」口径下直接测。

AWR 实际用的是 batch 内 z-score 后的 A，所以决定更新质量的不是全局 A std，
而是 **batch 内有效 A std**。本脚本直接模拟真实 batch（64 样本，跨约 2 局）：
  A_eff(V=0)  = zscore(G)           ← 现状（V≡0）
  A_eff(V=GBDT) = zscore(G − V_oof)  ← 值头完美（用 8 显式特征、out-of-fold 预测）
报两者 std 之比 = **值头路线对 AWR 的收益上限**（与是否补特征无关，是这条路线本身的上限）。
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from p38_upper import collect_G_pairs, GBDT

OUT = []


def main():
    samples = collect_G_pairs(20261127, 400, 2026)
    G = np.array([s[2] for s in samples])
    gid = np.array([s[0] for s in samples])
    X = np.array([s[1] for s in samples])

    # out-of-fold 预测（按局 5 折）
    gids = sorted(set(gid))
    rng = np.random.RandomState(11)
    rng.shuffle(gids)
    folds = np.array_split(gids, 5)
    V = np.zeros(len(G))
    for fi in range(5):
        ho = set(folds[fi])
        tr = set(gids) - ho
        m = np.array([q in tr for q in gid])
        h = ~m
        mod = GBDT(n_trees=150, depth=2, lr=0.1, rng_seed=fi + 5)
        mod.fit(X[m], G[m])
        V[h] = mod.predict(X[h])
    r2 = 1.0 - float(((V - G) ** 2).sum()) / float(((G - G.mean()) ** 2).sum())
    OUT.append(f"[Y0 OOF] R²(V,G)={r2:.4f}  G_std={G.std():.4f} "
               f"V_std={V.std():.4f}")

    # 模拟真实 batch：顺序取 64 个连续样本（跨约 2 局），共 2000 个 batch
    B = 64
    rngb = np.random.RandomState(2026)
    s0, s1, cross = [], [], []
    for _ in range(2000):
        st = rngb.randint(0, len(G) - B)
        sl = slice(st, st + B)
        g = G[sl]
        v = V[sl]
        cross.append(len(np.unique(gid[sl])))
        a0 = g - g.mean()
        a0 = a0 / (a0.std() + 1e-9)
        a1 = (g - v)
        a1 = a1 - a1.mean()
        a1 = a1 / (a1.std() + 1e-9)
        s0.append(a0.std())
        s1.append(a1.std())
        # 记录未归一化前的 std（归一化后必然都是 1，故另存原始量）
    # 重新按未归一化口径算
    r0, r1 = [], []
    for _ in range(2000):
        st = rngb.randint(0, len(G) - B)
        sl = slice(st, st + B)
        g = G[sl] - G[sl].mean()
        a = (G[sl] - V[sl])
        a = a - a.mean()
        r0.append(g.std())
        r1.append(a.std())
    r0 = np.array(r0)
    r1 = np.array(r1)
    OUT.append(f"[Y1 batch 跨局数] 均值={np.mean(cross):.2f} 中位={np.median(cross):.0f}")
    OUT.append(f"[Y1 A_eff std（V≡0）] 均值={r0.mean():.4f}")
    OUT.append(f"[Y1 A_eff std（V=完美OOF）] 均值={r1.mean():.4f}")
    OUT.append(f"[Y1 收益上限] 降幅={(1-r1.mean()/r0.mean())*100:.1f}% "
               f"（= 值头路线对 AWR 的方差缩减上限）")
    OUT.append(f"[Y2 对照：全局口径] 1−A²/G² 全局降幅="
               f"{(1-np.sqrt(1-r2))*100:.1f}%（batch 内口径才是 AWR 真正看到的）")

    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p38y_ceiling.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")


if __name__ == '__main__':
    main()
