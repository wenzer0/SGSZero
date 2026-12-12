# -*- coding: utf-8 -*-
"""
engine/p128_beyond_teacher.py —— Q1 数据信号性质诊断：超越教师 vs 规则复读

背景：P123 已证「state→引擎 AI 选择」可预测（0.456 vs 多数类 0.277，k=50，必要非充分）；
      纯 BC 上限=教师（蒸馏链已证）。本档回答：这份数据里有没有超越「模仿教师/复读规则」的成分。

三臂（冻结：数据源 bot/dataset.jsonl chooseToUse；按 gid 分组 5 折；seed 20261128；复用 P123 tokenizer+词袋）：
  ① 多数类基线（重跑确认 0.277）
  ② 标签扰动臂：把样本按「牌面规则可预测性」分层
       ruleCheckable：结果可由手牌规则直接推出（有杀→杀 / 有闪→闪 / 受伤有桃→桃 / 单牌名→该牌）
       rest：其余
     测模型在 ruleCheckable vs rest 上的准确率差
  ③ 反事实臂：只改手牌（删一张、加一张），标签取规则函数的确定性输出，训练+验证模型能否拟合

判据（写死）：
  若 |ruleCheckable − rest| < 5pt 且 反事实臂显著高于多数类 → 「Q1 信号含超越规则的成分」
  若高准确率几乎全来自 ruleCheckable、反事实臂 ≈多数类 → 「Q1 信号实质是规则复读，符合蒸馏链上限=教师」

用法：
  .venv/Scripts/python.exe engine/p128_beyond_teacher.py --folds 5
"""
import argparse
import copy
import json
import math
import os
import random
import re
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
    r = rec.get('result') or {}
    cards = r.get('cards') or []
    if cards:
        m = re.match(r'^([a-zA-Z_]+?)(\d+|x)?([shcdn])?([rb])?$', str(cards[0]))
        return m.group(1) if m else str(cards[0])
    b = r.get('bool')
    if b is True:
        return 'BOOL_TRUE'
    if b is False:
        return 'BOOL_FALSE'
    return 'PASS'


def rule_predictable(rec):
    """可由手牌规则直接推出的标签（规则可查表样本）"""
    st = rec.get('state') or {}
    hand = [c.get('name') for c in (st.get('hand') or [])]
    if not hand:
        return False
    chosen = label_of(rec)
    hp = st.get('hp', 0)
    maxhp = st.get('maxHp', 0)
    if 'sha' in hand and chosen == 'sha':
        return True
    if 'shan' in hand and chosen == 'shan':
        return True
    if hp < maxhp and 'tao' in hand and chosen == 'tao':
        return True
    names = set(hand)
    if len(names) == 1 and chosen in names:
        return True
    return False


RULE_POOL = ['sha', 'shan', 'tao', 'wuxie', 'juedou', 'nanman', 'wanjian', 'guohe',
             'shunshou', 'huogong', 'wuzhong', 'wugu', 'taoyuan', 'jiedao']


def cf_label(hand_names):
    """规则函数的确定性输出（反事实标签）"""
    if 'sha' in hand_names:
        return 'sha'
    if 'shan' in hand_names:
        return 'shan'
    if 'tao' in hand_names:
        return 'tao'
    return 'PASS'


def make_counterfactual(rec, rng):
    st = copy.deepcopy(rec.get('state') or {})
    hand = st.get('hand') or []
    if not hand:
        return None
    # 删一张、加一张（只改手牌）
    hand.pop(rng.randrange(len(hand)))
    newn = rng.choice(RULE_POOL)
    hand.append({'name': newn, 'number': rng.randint(1, 13), 'suit': 'spade', 'type': 'basic', 'v': 5, 'u': 5})
    names = [c.get('name') for c in hand]
    lab = cf_label(names)
    cards = [lab + '1'] if lab != 'PASS' else []
    return {'state': st, 'result': {'cards': cards, 'bool': None}, '_cf': True}


def featurize(recs, tok, V):
    X = np.zeros((len(recs), V), dtype=np.float32)
    for i, r in enumerate(recs):
        ids = tok.encode_state(r)[:256]
        for t in ids:
            if 0 <= t < V:
                X[i, t] += 1.0
        X[i] /= max(1.0, float(len(ids)))
    return X


def train_eval_folds(X, y, gids, folds, seed, epochs=400, lr=0.5, K=None):
    uniq = np.unique(gids)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    fidx = np.array([fold_of[g] for g in gids])
    if K is None:
        K = int(y.max()) + 1
    out = []
    for k in range(folds):
        tr = fidx != k
        va = fidx == k
        if tr.sum() == 0 or va.sum() == 0:
            continue
        Xtr = torch.tensor(X[tr]); ytr = torch.tensor(y[tr])
        Xva = torch.tensor(X[va]); yva = y[va]
        model = nn.Linear(X.shape[1], K)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        lossf = nn.CrossEntropyLoss()
        for _ in range(epochs):
            opt.zero_grad(); loss = lossf(model(Xtr), ytr); loss.backward(); opt.step()
        with torch.no_grad():
            pred = model(Xva).argmax(1).numpy()
        mc = Counter(y[tr]).most_common(1)[0][0]
        out.append({'fold': k, 'n': int(va.sum()), 'acc': float((pred == yva).mean()),
                    'majAcc': float((yva == mc).mean()),
                    'pred': pred.tolist(), 'y': yva.tolist(), 'vaMask': va})
    return out, fidx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'bot', 'dataset.jsonl'))
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--split-seed', type=int, default=20261128, dest='split_seed')
    ap.add_argument('--max-samples', type=int, default=110000, dest='max_samples')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--cf-count', type=int, default=40000, dest='cf_count')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)

    # ---- 加载 ----
    recs = []
    with open(args.data, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('kind') == 'chooseToUse':
                recs.append(r)
                if len(recs) >= args.max_samples:
                    break
    print(f'[data] chooseToUse {len(recs)}', flush=True)
    tok = Tokenizer.build(recs[:3000])
    V = max(tok.vocab.values()) + 1
    labels = [label_of(r) for r in recs]
    classes = sorted(set(labels))
    lab2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    y = np.array([lab2i[l] for l in labels], dtype=np.int64)
    gids = np.array([r.get('gid', -1) for r in recs])
    X = featurize(recs, tok, V)
    print(f'[feat] X={X.shape} k={K}', flush=True)

    # ---- ① 多数类 + 全样本模型（重跑确认 P123）----
    folds_out, fidx = train_eval_folds(X, y, gids, args.folds, args.split_seed, args.epochs, K=K)
    acc_all = sum(f['acc'] * f['n'] for f in folds_out) / max(1, sum(f['n'] for f in folds_out))
    acc_maj = sum(f['majAcc'] * f['n'] for f in folds_out) / max(1, sum(f['n'] for f in folds_out))
    print(f'[arm1] model={acc_all:.4f} majority={acc_maj:.4f}', flush=True)

    # ---- ② 分层：规则可查表 vs 其余 ----
    flags = np.array([rule_predictable(r) for r in recs])
    print(f'[strata] ruleCheckable={int(flags.sum())} rest={int((~flags).sum())}', flush=True)

    # 逐折按层统计预测正确率（复用同一模型的 pred）
    sub = {'rule': [0, 0], 'rest': [0, 0]}
    for f in folds_out:
        va = f['vaMask']
        pred = np.array(f['pred']); yy = np.array(f['y'])
        fl = flags[va]
        for grp, m in (('rule', fl), ('rest', ~fl)):
            if m.sum() == 0:
                continue
            sub[grp][0] += int((pred[m] == yy[m]).sum())
            sub[grp][1] += int(m.sum())
    acc_rule = sub['rule'][0] / max(1, sub['rule'][1])
    acc_rest = sub['rest'][0] / max(1, sub['rest'][1])
    gap = acc_rule - acc_rest
    print(f'[strata acc] ruleCheckable={acc_rule:.4f} (n={sub["rule"][1]}) '
          f'rest={acc_rest:.4f} (n={sub["rest"][1]}) gap={gap*100:+.1f}pt', flush=True)

    # ---- ③ 反事实臂 ----
    rng = random.Random(args.split_seed)
    cf_recs = []
    for r in recs:
        if len(cf_recs) >= args.cf_count:
            break
        c = make_counterfactual(r, rng)
        if c:
            cf_recs.append(c)
    cf_labels = [label_of(r) for r in cf_recs]
    cf_classes = sorted(set(cf_labels) | set(classes))
    cf_lab2i = {c: i for i, c in enumerate(cf_classes)}
    cfK = len(cf_classes)
    cf_y = np.array([cf_lab2i[l] for l in cf_labels], dtype=np.int64)
    # 用原 gid 的对应关系分组（伪样本继承原样本 gid）
    cf_gids = np.array([recs[i].get('gid', -1) for i in range(len(cf_recs))])
    cf_X = featurize(cf_recs, tok, V)
    cf_folds, _ = train_eval_folds(cf_X, cf_y, cf_gids, args.folds, args.split_seed, args.epochs, K=cfK)
    cf_acc = sum(f['acc'] * f['n'] for f in cf_folds) / max(1, sum(f['n'] for f in cf_folds))
    cf_maj = sum(f['majAcc'] * f['n'] for f in cf_folds) / max(1, sum(f['n'] for f in cf_folds))
    print(f'[arm3 counterfactual] model={cf_acc:.4f} majority={cf_maj:.4f} n={len(cf_recs)}', flush=True)

    # ---- 判据 ----
    cond_a = abs(gap) < 0.05 and (cf_acc - cf_maj) > 0.05
    verdict = ('Q1 信号含超越规则的成分' if cond_a
               else 'Q1 信号实质是规则复读（符合蒸馏链上限=教师）')

    # Wilson CI
    p_rule, rlo, rhi = wilson(sub['rule'][0], sub['rule'][1])
    p_rest, slo, shi = wilson(sub['rest'][0], sub['rest'][1])
    p_cf, clo, chi = wilson(int(round(cf_acc * sum(f['n'] for f in cf_folds))), sum(f['n'] for f in cf_folds))

    out = {'config': {'data': args.data, 'kind': 'chooseToUse', 'samples': len(recs),
                      'folds': args.folds, 'splitSeed': args.split_seed,
                      'tokenizer': 'P123 tokenizer（src/tok/tokenizer.py）+ 词袋',
                      'vocabSize': V, 'k': K, 'epochs': args.epochs,
                      'cfCount': len(cf_recs),
                      'ruleDefinition': '有杀→杀 / 有闪→闪 / 受伤有桃→桃 / 单牌名→该牌'},
           'arm1': {'modelAcc': acc_all, 'majorityAcc': acc_maj},
           'arm2_strata': {'ruleCheckable': {'n': sub['rule'][1], 'acc': p_rule, 'ci': [rlo, rhi]},
                           'rest': {'n': sub['rest'][1], 'acc': p_rest, 'ci': [slo, shi]},
                           'gap': gap},
           'arm3_counterfactual': {'n': len(cf_recs), 'modelAcc': cf_acc, 'majorityAcc': cf_maj,
                                   'ci': [clo, chi], 'deltaVsMajority': cf_acc - cf_maj},
           'foldDetail': [{'fold': f['fold'], 'n': f['n'], 'acc': f['acc'], 'majAcc': f['majAcc']} for f in folds_out],
           'cfFoldDetail': [{'fold': f['fold'], 'n': f['n'], 'acc': f['acc'], 'majAcc': f['majAcc']} for f in cf_folds],
           'verdict': verdict,
           'criteria': {'gapLt5pt': abs(gap) < 0.05, 'cfAboveMajorityBy5pt': (cf_acc - cf_maj) > 0.05}}
    with open(os.path.join(args.out, 'p128_beyond_teacher.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'\n判定：{verdict}')
    print('saved p128_beyond_teacher.json')


if __name__ == '__main__':
    main()
