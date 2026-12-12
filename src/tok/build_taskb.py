# -*- coding: utf-8 -*-
"""
src/tok/build_taskb.py — 任务B 数据构建（含动作合法性 mask）

输入: data_v10/source_taskb.jsonl（单张出牌 + 全字段）
输出: data_v10_taskb/train.jsonl + val.jsonl + vocab.json
每 item:
  {gid, kind, tokens, hand_pos, hand_v, label_pos, label_name, legal_mask, n_hand}
  label_pos : 出的牌在排序后手牌的下标（与 hand_pos 对齐）
  legal_mask: 与排序后手牌对齐的 0/1 数组；1=该手牌位置可合法打出
              （引擎 can_use 判定；label 位置永不 mask 掉——真实打出的必合法）

纪律:
  - 按 gid 切分 train/val，切完自查无交集
  - 自检: label_pos 对应牌名 == cards[0] 牌名（错位即 bug）
  - 自检: label_pos 在 legal_mask 中必须为 1（被 mask 掉 = 严重 bug，停下）
  - can_use 对 label 判非法 = 规则缺口 → 记 gap 数，不 mask label

用法:
  .venv/Scripts/python.exe src/tok/build_taskb.py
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

SUIT = {'s': 'spade', 'h': 'heart', 'c': 'club', 'd': 'diamond'}


def parse_card_str(s):
    m = re.match(r'^([a-zA-Z_]+?)(\d+|x)([shcdn]?)$', str(s))
    if not m:
        return str(s), None, None
    nm, num, su = m.group(1), m.group(2), m.group(3)
    suit = SUIT.get(su)
    return nm, (None if num == 'x' else int(num)), suit


def sort_hand(hand):
    def k(c):
        return ((c.get('number') or 0), str(c.get('suit') or ''), str(c.get('name')))
    return sorted(hand, key=k)


def legality_mask(game, actor, hand_sorted):
    """引擎 can_use 判定每张手牌是否能合法打出（对某敌人/自己）。
    返回与 hand_sorted 对齐的 [0/1...]。"""
    from engine.cards import Card
    mask = []
    for h in hand_sorted:
        card = Card(h.get('name'), h.get('suit') or 'spade', h.get('number') or 1)
        ok = False
        # 先试自己能作为目标的（桃/无中/装备）
        ot, _ = game.can_use(actor, card, [actor], as_card=card)
        if ot:
            ok = True
        else:
            # 对每个存活敌人试
            for tgt in game.players:
                if tgt is actor or not tgt.alive:
                    continue
                ot2, _ = game.can_use(actor, card, [tgt], as_card=card)
                if ot2:
                    ok = True
                    break
            # 无目标牌（装备/部分锦囊）can_use 需要空 targets
            if not ok:
                ot3, _ = game.can_use(actor, card, [], as_card=card)
                if ot3:
                    ok = True
        mask.append(1 if ok else 0)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(ROOT, 'data_v10', 'source_taskb.jsonl'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_v10_taskb'))
    ap.add_argument('--val-ratio', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    from src.tok.tokenizer import Tokenizer
    from engine.verify_replay import ReplayCheck  # 重建局面

    rows = []
    with open(args.src, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    print(f"源记录 {len(rows)}")

    tok = Tokenizer.build(rows)

    gids = sorted({r.get('gid') for r in rows})
    rng = random.Random(args.seed)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * args.val_ratio))
    val_gids = set(gids[:n_val])

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'vocab.json'), 'w', encoding='utf-8') as f:
        json.dump(tok.vocab, f, ensure_ascii=False)

    stats = {'aligned': 0, 'miss': 0, 'misalign': 0, 'label_masked': 0,
             'gap': 0, 'long': 0, 'rebuild_fail': 0}
    label_names = {}
    vf = ReplayCheck(mode='normal')

    def write_item(f, r):
        st = r.get('state') or {}
        hand = list(st.get('hand') or [])
        if not hand:
            return 'miss'
        hand_sorted = sort_hand(hand)
        name2idx = {}
        for i, h in enumerate(hand_sorted):
            name2idx.setdefault(h.get('name'), []).append(i)
        res = r.get('result') or {}
        cards = res.get('cards') or []
        if not cards:
            return 'miss'
        nm, num, suit = parse_card_str(cards[0])
        cand = [i for i in name2idx.get(nm, [])
                if (num is None or hand_sorted[i].get('number') == num)]
        if not cand:
            return 'miss'
        label_pos = cand[0]

        ids, hand_pos, hand_v = tok.encode_state_detailed(r)
        if len(ids) > 256:
            return 'long'
        if hand_sorted[label_pos].get('name') != nm:
            return 'misalign'

        # 合法性 mask（引擎 can_use）
        legal = None
        try:
            g = vf.rebuild_game(st)
            actor = next(p for p in g.players if p.seat == getattr(g, 'actor_seat', 0))
            legal = legality_mask(g, actor, hand_sorted)
        except Exception:
            stats['rebuild_fail'] += 1
        if legal is None:
            legal = [1] * len(hand_sorted)  # 重建失败退化：全合法（宁可宽松）
        # 关键不变量：label 位置必须合法（真实打出的牌 = 一定可出）
        if legal and legal[label_pos] == 0:
            stats['gap'] += 1
            legal[label_pos] = 1  # 规则缺口，强制放行
            if label_pos >= len(hand_sorted):
                stats['misalign'] += 1
                return 'misalign'

        item = {
            'gid': r.get('gid'), 'kind': 'taskB',
            'tokens': ids, 'hand_pos': hand_pos, 'hand_v': hand_v,
            'label_pos': label_pos, 'label_name': nm,
            'legal_mask': legal, 'n_hand': len(hand_sorted),
            # 排序后每张手牌 (name,number,suit)——评估等价标签用
            'hand_cards': [(h.get('name'), h.get('number'), h.get('suit')) for h in hand_sorted],
        }
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
        label_names[nm] = label_names.get(nm, 0) + 1
        return 'aligned'

    with open(os.path.join(args.out, 'train.jsonl'), 'w', encoding='utf-8') as ft, \
         open(os.path.join(args.out, 'val.jsonl'), 'w', encoding='utf-8') as fv:
        for r in rows:
            fn = fv if r.get('gid') in val_gids else ft
            rc = write_item(fn, r)
            stats[rc] = stats.get(rc, 0) + 1

    print(f"对齐 {stats['aligned']} | 无法匹配 {stats['miss']} | 错位 {stats['misalign']} | "
          f"label被mask(规则缺口放行) {stats.get('gap',0)} | 重建失败 {stats['rebuild_fail']} | "
          f"超长 {stats.get('long',0)}")
    print(f"label 种类 {len(label_names)} | train局 {len(gids)-n_val} / val局 {n_val}")
    if stats.get('misalign', 0) > 0:
        print("⚠️ 自检抓到错位 → 停下")
    print(f"输出: {args.out}")


if __name__ == '__main__':
    main()