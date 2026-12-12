# -*- coding: utf-8 -*-
"""
engine/p103_value_diag.py —— 离线价值诊断：状态能否预测胜负？

门禁说明（用户裁定）：bot/dataset.jsonl 15.3 万条**不含每局胜负字段**
（顶层键仅 gid/isSelf/kind/result/state），故不在原集上自造标签。
本脚本用 engine/selfplay.py 同款载体（DoudizhuGame + RuleAI）重新产一批**带真实终局
winner** 的标注集（标签来自引擎 run_full_game 返回，非人工构造），再做离线诊断：

  问题：给定决策点状态，能否预测「该玩家所属阵营最终获胜」？
  读法：AUC 显著 > 0.5 → 状态含胜负信息（训练目标脱钩假说成立的前提）
        AUC ≈ 0.5     → 该载体该特征口径下状态无可预测的胜负信息

用法：
  .venv/Scripts/python.exe engine/p103_value_diag.py --games 2000 --out engine/output
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SKILL_SIMPLE = {'sha', 'shan', 'tao', 'wuxie', 'juedou', 'nanman', 'wanjian'}


def feats_for(game, p):
    """决策点状态 → 数值特征（轻量、可解释；不含动作信息）。"""
    others = [q for q in game.alive_players() if q is not p]
    o_hand = [q.countCards('h') for q in others] or [0]
    o_hp = [q.hp for q in others] or [0]
    hand = list(p.hand)
    f = [
        1.0,
        1.0 if getattr(p, 'identity', None) == 'zhu' else 0.0,
        p.hp / max(1, p.maxHp),
        (p.hp - p.maxHp) / 10.0,
        len(hand) / 10.0,
        sum(1 for c in hand if c.name == 'sha') / 5.0,
        sum(1 for c in hand if c.name in ('shan', 'tao')) / 5.0,
        sum(1 for c in hand if c.name in SKILL_SIMPLE) / 8.0,
        game.roundNumber / 20.0,
        len(game.pile) / 100.0,
        float(np.mean(o_hand)) / 10.0,
        float(min(o_hp)) / 5.0,
        float(sum(1 for q in game.players if not q.alive)) / 3.0,
        float(len(others)) / 3.0,
    ]
    return f


class Rec(RuleAI):
    """规则 AI + 记录决策点特征（不改变策略，纯观测）。"""

    def __init__(self, rng=None, rows=None):
        super().__init__(rng=rng)
        self.rows = rows if rows is not None else []

    def use_phase_action(self, game, p):
        try:
            self.rows.append({'f': feats_for(game, p), 'identity': getattr(p, 'identity', None)})
        except Exception:
            pass
        return super().use_phase_action(game, p)


def build_dataset(games, seed_start, mode='binglin', max_rounds=200):
    rows = []
    wins = {'zhu': 0, 'fan': 0, None: 0}
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        rec_rows = []
        strat = Rec(rng=rng, rows=rec_rows)
        game = DoudizhuGame(rng=rng, strat=strat, mode=mode)
        res = game.run_full_game(max_rounds=max_rounds)
        winner = res.get('winner')
        wins[winner] += 1
        for r in rec_rows:
            if r['identity'] is None or winner is None:
                continue
            rows.append({'gid': i, 'f': r['f'], 'y': 1.0 if winner == r['identity'] else 0.0,
                         'identity': r['identity']})
    return rows, wins


def auc_score(y, p):
    y = np.asarray(y, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    pos = p[y > 0.5]
    neg = p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    # 秩和法（含并列折半）
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float32)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float32)
    # 处理并列：同值取平均秩
    vals = p[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    rsum = ranks[y > 0.5].sum()
    n1, n0 = len(pos), len(neg)
    return float((rsum - n1 * (n1 + 1) / 2.0) / (n1 * n0))


class LR(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_eval(rows, folds=5, epochs=120, lr=1e-2):
    X = torch.tensor([r['f'] for r in rows], dtype=torch.float32)
    y = torch.tensor([r['y'] for r in rows], dtype=torch.float32)
    gid = np.array([r['gid'] for r in rows])
    uniq = np.unique(gid)
    rng = np.random.RandomState(42)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    fold_idx = np.array([fold_of[g] for g in gid])

    aucs, accs = [], []
    for k in range(folds):
        tr = fold_idx != k
        te = fold_idx == k
        if te.sum() == 0 or tr.sum() == 0:
            continue
        # 标准化
        mu = X[tr].mean(0, keepdim=True)
        sd = X[tr].std(0, keepdim=True) + 1e-6
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        model = LR(X.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            opt.zero_grad()
            loss = lossf(model(Xtr), y[tr])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pr = torch.sigmoid(model(Xte)).numpy()
        aucs.append(auc_score(y[te].numpy(), pr))
        accs.append(float(((pr > 0.5) == (y[te].numpy() > 0.5)).mean()))
    return aucs, accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=2000)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--mode', default='binglin', choices=['binglin', 'normal'])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(7)

    print(f'[data] 生成标注集：{args.games} 局（标签=引擎终局 winner）...', flush=True)
    rows, wins = build_dataset(args.games, args.seed_start, mode=args.mode)
    print(f'[data] 决策点样本={len(rows)}  地主胜={wins["zhu"]} 农民胜={wins["fan"]} 平={wins[None]}', flush=True)
    pos = sum(1 for r in rows if r['y'] > 0.5)
    print(f'[data] 正例(获胜阵营决策点)={pos} ({100*pos/max(1,len(rows)):.1f}%)', flush=True)

    aucs, accs = train_eval(rows)
    print('\n===== 离线价值诊断（5-fold，按 gid 分组防泄漏）=====')
    for i, (a, c) in enumerate(zip(aucs, accs)):
        print(f'  fold{i+1}: AUC={a:.4f} ACC={c:.4f}')
    print(f'  AUC 均值={np.mean(aucs):.4f} ± {np.std(aucs):.4f}')
    print(f'  ACC 均值={np.mean(accs):.4f} ± {np.std(accs):.4f}')
    print('=' * 46)
    summary = {
        'games': args.games, 'samples': len(rows), 'wins': wins,
        'posRate': pos / max(1, len(rows)),
        'aucMean': float(np.mean(aucs)), 'aucStd': float(np.std(aucs)),
        'accMean': float(np.mean(accs)), 'accStd': float(np.std(accs)),
        'aucs': [float(a) for a in aucs], 'accs': [float(c) for c in accs],
        'note': '标签来自引擎终局 winner；原 bot/dataset.jsonl 无胜负字段，未自造标签',
    }
    with open(os.path.join(args.out, 'p103_value_diag.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print('saved p103_value_diag.json')


if __name__ == '__main__':
    main()
