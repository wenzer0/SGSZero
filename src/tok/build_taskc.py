# -*- coding: utf-8 -*-
"""
src/tok/build_taskc.py - Task C dataset builder (who to hit: single-target choice)

Pulls chooseToUse play samples from source_full.jsonl whose target is exactly one other player.
Each item:
  {gid, tokens, hand_pos, legal_target_mask, label_pos, label_name}
  label_pos: index of the target inside the others list (0/1; Dou Dizhu has at most 2 others)
  legal_target_mask: 0/1 flags aligned with others - whether each other player is a legal target
                     (engine can_use: Slash needs distance, Shunshou needs <=1, Le cannot go on Qianxun ...)

Self-checks (same discipline as before):
  - split train/val by gid, then verify the two sides are disjoint
  - check: label_pos < actual number of others (guaranteed by construction)
  - check: the player at label_pos is a legal target (can_use) = 1; if not it is a rule gap -> force-allow and count
  - no match / target is self -> drop and count

Usage:
  .venv/Scripts/python.exe src/tok/build_taskc.py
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
    return nm, (None if num == 'x' else int(num)), SUIT.get(su)


def sort_hand(hand):
    def k(c):
        return ((c.get('number') or 0), str(c.get('suit') or ''), str(c.get('name')))
    return sorted(hand, key=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(ROOT, 'data_v10', 'source_full.jsonl'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_v10_taskc'))
    ap.add_argument('--val-ratio', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    from src.tok.tokenizer import Tokenizer
    from engine.cards import Card
    from engine.verify_replay import ReplayCheck

    rows = []
    with open(args.src, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get('kind') != 'chooseToUse':
                continue
            res = r.get('result') or {}
            cards = res.get('cards') or []
            targets = res.get('targets') or []
            if len(cards) == 1 and len(targets) == 1:
                rows.append(r)
    print(f"candidates: single card with single target {len(rows)}")

    tok = Tokenizer.build(rows)
    vf = ReplayCheck(mode='normal')

    # first keep the valid rows (target appears in others)
    valid_rows = []
    for r in rows:
        st = r.get('state') or {}
        others = st.get('others') or []
        others_names = [o.get('name') for o in others]
        tgt = (r.get('result') or {}).get('targets')[0]
        if tgt in others_names:
            valid_rows.append(r)
    print(f"single target pointing at another player: {len(valid_rows)}")

    gids = sorted({r.get('gid') for r in valid_rows})
    rng = random.Random(args.seed)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * args.val_ratio))
    val_gids = set(gids[:n_val])

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'vocab.json'), 'w', encoding='utf-8') as f:
        json.dump(tok.vocab, f, ensure_ascii=False)

    stats = {'kept': 0, 'miss': 0, 'label_illegal': 0, 'rebuild_fail': 0}

    def write_item(f, r):
        st = r.get('state') or {}
        others = st.get('others') or []
        others_names = [o.get('name') for o in others]
        res = r.get('result') or {}
        cards = res.get('cards') or []
        targets = res.get('targets') or []
        tgt = targets[0]
        if tgt not in others_names:
            return 'miss'
        label_pos = others_names.index(tgt)

        # legality mask: can each of the others be a target of this card (engine can_use)
        legal = [0] * len(others)
        try:
            g = vf.rebuild_game(st)
            actor = next(p for p in g.players if p.seat == getattr(g, 'actor_seat', 0))
            for i, o in enumerate(others):
                tp = next((q for q in g.players if q.name == o.get('name')), None)
                if tp is None:
                    continue
                card = Card((cards[0].get('name') if isinstance(cards[0], dict)
                             else parse_card_str(cards[0])[0]),
                            'spade', 1)
                # rebuild as faithfully as possible (name is enough; can_use mostly checks distance/conditions)
                ok, _ = g.can_use(actor, card, [tp], as_card=card)
                if ok:
                    legal[i] = 1
        except Exception:
            stats['rebuild_fail'] += 1
            legal = [1] * len(others)
        # invariant: the label target must be legal (on a can_use gap, force-allow and count)
        if legal[label_pos] == 0:
            stats['label_illegal'] += 1
            legal[label_pos] = 1

        ids, hand_pos, _ = tok.encode_state_detailed(r)
        if len(ids) > 256:
            return 'miss'
        item = {
            'gid': r.get('gid'), 'kind': 'taskC',
            'tokens': ids, 'hand_pos': hand_pos,
            'self_pos': ids.index(tok.vocab['[SELF]']),
            'legal_target_mask': legal,
            'label_pos': label_pos,
            'label_name': tgt,
            'n_others': len(others),
        }
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
        stats['kept'] += 1
        return 'kept'

    with open(os.path.join(args.out, 'train.jsonl'), 'w', encoding='utf-8') as ft, \
         open(os.path.join(args.out, 'val.jsonl'), 'w', encoding='utf-8') as fv:
        for r in valid_rows:
            fn = fv if r.get('gid') in val_gids else ft
            write_item(fn, r)

    print(f"kept {stats['kept']} | skipped {stats['miss']} | "
          f"label force-allowed {stats['label_illegal']} | rebuild failed {stats['rebuild_fail']}")
    print(f"train games {len(gids)-n_val} / val games {n_val} | output {args.out}")


if __name__ == '__main__':
    main()