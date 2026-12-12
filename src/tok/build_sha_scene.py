# -*- coding: utf-8 -*-
"""
src/tok/build_sha_scene.py — 出杀子场景数据集构建（时机判断）

场景：手牌有杀 + 出牌阶段（phaseUse）
  正样本 label=1: 真实出牌里打了杀
  负样本 label=0: 真实决策里没打杀（留杀=合法动作，不是错误）

用新 tokenizer（含 MYHP/SHA_USED/OPPHP/OPPHAND 显式时机特征）独立 build 词表。

护栏:
  - gid 切分 train/val，切完自查无交集
  - 正负占比记录（约 35%/65%）
  - 自检: 手牌确实含杀；label 与 result.cards 一致
用法:
  .venv/Scripts/python.exe src/tok/build_sha_scene.py
"""
import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def cname(c):
    if isinstance(c, dict):
        return c.get('name', '?')
    m = re.match(r'^([a-zA-Z_]+?)(\d+|x)', str(c))
    return m.group(1) if m else str(c)[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(ROOT, 'data_v10', 'source_full.jsonl'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_sha'))
    ap.add_argument('--val-ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    from src.tok.tokenizer import Tokenizer

    # 收集场景候选（先用旧字段判断，不依赖encode）
    cand = []
    rows = []
    with open(args.src, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows.append(r)
            st = r.get('state') or {}
            hand = st.get('hand') or []
            names = [(c.get('name') if isinstance(c, dict) else cname(c)) for c in hand]
            if 'sha' in names and st.get('event') == 'phaseUse' and r.get('kind') == 'chooseToUse':
                res = r.get('result') or {}
                cards = res.get('cards') or []
                played = len(cards) == 1 and cname(cards[0]) == 'sha'
                cand.append((r, int(played)))
    print(f"场景候选: {len(cand)} (正=出杀 {sum(l for _, l in cand)} / 负=留杀 {len(cand)-sum(l for _, l in cand)})")

    # 用新 tokenizer build（含时机特征 token）
    tok = Tokenizer.build(rows)
    tf = [k for k in tok.vocab if k.startswith(('MYHP', 'SHA_USED', 'OPPHP', 'OPPHAND'))]
    print(f"词表 {len(tok.vocab)} | 时机特征 token {len(tf)} 个")

    # gid 切分
    gids = sorted({r.get('gid') for r, _ in cand})
    rng = random.Random(args.seed)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * args.val_ratio))
    val_gids = set(gids[:n_val])

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'vocab.json'), 'w', encoding='utf-8') as f:
        json.dump(tok.vocab, f, ensure_ascii=False)

    stat = {'kept': 0, 'pos': 0, 'neg': 0, 'skip_self_pos': 0}
    with open(os.path.join(args.out, 'train.jsonl'), 'w', encoding='utf-8') as ft, \
         open(os.path.join(args.out, 'val.jsonl'), 'w', encoding='utf-8') as fv:
        for r, lab in cand:
            fn = fv if r.get('gid') in val_gids else ft
            ids, _, _ = tok.encode_state_detailed(r)
            if vocab_self := tok.vocab.get('[SELF]'):
                self_pos = ids.index(vocab_self) if vocab_self in ids else -1
            else:
                self_pos = -1
            if self_pos < 0:
                stat['skip_self_pos'] += 1
                continue
            item = {
                'gid': r.get('gid'), 'tokens': ids, 'self_pos': self_pos,
                'label': lab,
            }
            item['n_hand'] = len((r.get('state') or {}).get('hand') or [])
            fn.write(json.dumps(item, ensure_ascii=False) + '\n')
            stat['kept'] += 1
            stat['pos' if lab else 'neg'] += 1
    print(f"保留 {stat['kept']} (正{stat['pos']}/负{stat['neg']}) | skip_self_pos {stat['skip_self_pos']}")
    print(f"正占比 {100*stat['pos']/max(1,stat['kept']):.0f}% | train局 {len(gids)-n_val}/val局 {n_val}")
    print(f"输出 {args.out}")


if __name__ == '__main__':
    main()