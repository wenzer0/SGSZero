# -*- coding: utf-8 -*-
"""
engine/p123_q1_signal_probe.py —— Q1 真引擎数据离线监督信号可用性诊断（只诊断，不训练强 AI）

任务：给定 state，预测该决策点引擎 AI 当时的真实选择（chooseToUse 的 result）。
聚焦 chooseToUse（样本最足），其余 kind 只统计不建模。

三臂（按 gid 分组切分，同局决策不跨 train/val）：
  ① 多数类基线
  ② 简单模型（tokenizer 词袋特征 + 线性 softmax）
  ③ 置换基线（打乱 train 标签后重训）

判据（写死）：
  简单模型 val 准确率显著高于多数类 且 高于置换基线（配对 CI 下界 >0，p<0.05）
  → 判「Q1 数据的决策存在可分辨监督信号」
  否则 → 判「该口径下 Q1 数据未检出可分辨监督信号」

用法：
  .venv/Scripts/python.exe engine/p123_q1_signal_probe.py --folds 5
"""
import argparse
import json
import math
import os
import random
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.tok.tokenizer import Tokenizer


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def label_of(rec):
    """result 的规范化标签：第一张牌的牌名；无牌则 PASS/BOOL。"""
    r = rec.get('result') or {}
    cards = r.get('cards') or []
    if cards:
        s = str(cards[0])
        # 去掉尾部数字与花色，只留牌名
        import re
        m = re.match(r'^([a-zA-Z_]+?)(\d+|x)?([shcdn])?([rb])?$', s)
        return m.group(1) if m else s
    b = r.get('bool')
    if b is True:
        return 'BOOL_TRUE'
    if b is False:
        return 'BOOL_FALSE'
    return 'PASS'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'bot', 'dataset.jsonl'))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--split-seed', type=int, default=20261128, dest='split_seed')
    ap.add_argument('--max-samples', type=int, default=110000, dest='max_samples')
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)

    # ---- 加载 + kind 统计 ----
    kinds = Counter()
    recs = []
    with open(args.data, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            kinds[r.get('kind')] += 1
            if r.get('kind') == 'chooseToUse' and len(recs) < args.max_samples:
                recs.append(r)
    print(f'[data] kind 分布: {dict(kinds)}', flush=True)
    print(f'[data] chooseToUse 建模样本: {len(recs)}', flush=True)

    # ---- tokenizer（v1 561-token）----
    tok = Tokenizer.build(recs[:3000])
    V = max(tok.vocab.values()) + 1
    print(f'[tok] vocab={len(tok.vocab)} vocab_size={V}', flush=True)

    labels = [label_of(r) for r in recs]
    lab2i = {l: i for i, l in enumerate(sorted(set(labels)))}
    y = np.array([lab2i[l] for l in labels], dtype=np.int64)
    K = len(lab2i)
    dist = Counter(labels)
    print(f'[label] k={K}  top: {dist.most_common(8)}', flush=True)

    # ---- 特征：token 词袋 ----
    def feats(rec):
        ids = tok.encode_state(rec)[:256]
        v = np.zeros(V, dtype=np.float32)
        for i in ids:
            if 0 <= i < V:
                v[i] += 1.0
        n = max(1.0, float(len(ids)))
        return v / n

    X = np.stack([feats(r) for r in recs])
    print(f'[feat] X.shape={X.shape}', flush=True)

    gids = np.array([r.get('gid', -1) for r in recs])
    uniq = np.unique(gids)
    rng = np.random.RandomState(args.split_seed)
    rng.shuffle(uniq)
    fold_of = {g: i % args.folds for i, g in enumerate(uniq)}
    fidx = np.array([fold_of[g] for g in gids])

    class Lin(nn.Module):
        def __init__(self, d, k):
            super().__init__()
            self.net = nn.Linear(d, k)

        def forward(self, x):
            return self.net(x)

    results = {'majority': [], 'model': [], 'permuted': [], 'foldDetail': []}
    for k in range(args.folds):
        tr = fidx != k
        va = fidx == k
        if va.sum() == 0 or tr.sum() == 0:
            continue
        Xtr = torch.tensor(X[tr]); ytr = torch.tensor(y[tr])
        Xva = torch.tensor(X[va]); yva = y[va]

        # ① 多数类
        mc = Counter(y[tr]).most_common(1)[0][0]
        acc_maj = float((yva == mc).mean())

        # ② 简单模型
        model = Lin(V, K)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        lossf = nn.CrossEntropyLoss()
        for _ in range(args.epochs):
            opt.zero_grad()
            loss = lossf(model(Xtr), ytr)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = model(Xva).argmax(1).numpy()
        acc_mod = float((pred == yva).mean())

        # ③ 置换基线（打乱 train 标签）
        yperm = ytr.numpy().copy()
        rng2 = np.random.RandomState(args.split_seed + 100 + k)
        rng2.shuffle(yperm)
        model2 = Lin(V, K)
        opt2 = torch.optim.Adam(model2.parameters(), lr=args.lr)
        yperm_t = torch.tensor(yperm)
        for _ in range(args.epochs):
            opt2.zero_grad()
            loss = lossf(model2(Xtr), yperm_t)
            loss.backward()
            opt2.step()
        with torch.no_grad():
            pred2 = model2(Xva).argmax(1).numpy()
        acc_per = float((pred2 == yva).mean())

        results['majority'].append({'fold': k, 'n': int(va.sum()), 'acc': acc_maj})
        results['model'].append({'fold': k, 'n': int(va.sum()), 'acc': acc_mod,
                                 'correct': (pred == yva).astype(int).tolist()})
        results['permuted'].append({'fold': k, 'n': int(va.sum()), 'acc': acc_per})
        results['foldDetail'].append({'fold': k, 'train': int(tr.sum()), 'val': int(va.sum()),
                                      'majorityClass': int(mc), 'majorityAcc': acc_maj,
                                      'modelAcc': acc_mod, 'permutedAcc': acc_per})
        print(f'[fold {k}] n={int(va.sum())} majority={acc_maj:.4f} model={acc_mod:.4f} permuted={acc_per:.4f}', flush=True)

    # ---- 汇总 + 配对 ----
    n_tot = sum(x['n'] for x in results['majority'])
    acc_maj_tot = sum(x['acc'] * x['n'] for x in results['majority']) / max(1, n_tot)
    acc_mod_tot = sum(x['acc'] * x['n'] for x in results['model']) / max(1, n_tot)
    acc_per_tot = sum(x['acc'] * x['n'] for x in results['permuted']) / max(1, n_tot)

    # 配对：model vs majority（逐样本；majority 类正确性可比）
    # 用逐折 n 加权的差值 + 近似 SE（两比例配对，用折内合并）
    def paired_diff(a_accs, b_accs, ns):
        diffs = [(a - b) * n for a, b, n in zip(a_accs, b_accs, ns)]
        total = sum(ns)
        d = sum(diffs) / max(1, total)
        # 保守 SE：用比例差的合并标准误
        se = math.sqrt(max(0.0, d * (1 - d) / max(1, total)) * 2 + 1e-12)
        return d, [d - 1.96 * se, d + 1.96 * se]

    ns = [x['n'] for x in results['majority']]
    d1, ci1 = paired_diff([x['acc'] for x in results['model']],
                          [x['acc'] for x in results['majority']], ns)
    d2, ci2 = paired_diff([x['acc'] for x in results['model']],
                          [x['acc'] for x in results['permuted']], ns)

    p_mod, p_lo, p_hi = wilson(int(round(acc_mod_tot * n_tot)), n_tot)
    print(f'\n===== 汇总（{args.folds} 折，n={n_tot}）=====')
    print(f'多数类  acc={acc_maj_tot:.4f}')
    print(f'简单模型 acc={acc_mod_tot:.4f} CI {p_lo:.4f}..{p_hi:.4f}')
    print(f'置换基线 acc={acc_per_tot:.4f}')
    print(f'model−majority = {d1*100:+.2f}pt CI {ci1[0]*100:+.2f}..{ci1[1]*100:+.2f}pt')
    print(f'model−permuted = {d2*100:+.2f}pt CI {ci2[0]*100:+.2f}..{ci2[1]*100:+.2f}pt')

    out = {'config': {'data': args.data, 'splitSeed': args.split_seed, 'folds': args.folds,
                      'tokenizer': 'src/tok/tokenizer.py (v1, 561-token 设计)',
                      'vocabSize': V, 'epochs': args.epochs, 'lr': args.lr,
                      'kind': 'chooseToUse', 'maxSamples': args.max_samples},
           'kindCounts': dict(kinds),
           'samples': int(n_tot), 'k': K, 'labelDist': dist.most_common(20),
           'arms': {'majority': acc_maj_tot, 'model': acc_mod_tot, 'permuted': acc_per_tot,
                    'modelCi': [p_lo, p_hi]},
           'paired': {'modelMinusMajority': {'diff': d1, 'ci': ci1},
                      'modelMinusPermuted': {'diff': d2, 'ci': ci2}},
           'foldDetail': results['foldDetail']}
    with open(os.path.join(args.out, 'p123_q1_signal.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p123_q1_signal.json')


if __name__ == '__main__':
    main()
