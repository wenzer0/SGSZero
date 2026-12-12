# -*- coding: utf-8 -*-
"""Deployment consistency: legal_mask is computed live from engine can_use (no more all-1 / None).

Key fix (2026-11-01): you must NOT "try an empty target first". can_use is lax about empty
targets: a Slash with an empty target list still returns True, since only the targets actually
passed in get validated. That marks a Slash legal in the mask, yet after B picks it C finds

no real target -> silent fallback.
Correct rule (identical to super_player dispatch and the rule AI, hard-classified by card type):
  - equip           -> try an empty target (equipment simply equips)
  - tao/wuzhong/jiu -> try self (target = self)

  - everything else (Slash / trick) -> try each living opponent only (never an empty target!)
"""
from engine.cards import Card

SELF_TARGET = {'tao', 'wuzhong', 'jiu'}


def compute_legal_mask(game, p, hand_sorted):
    """Returns a legality mask aligned with hand_sorted (1 = can genuinely be played right now)."""
    legal = []
    for h in hand_sorted:
        card = Card(h.get('name'), h.get('suit') or 'spade',
                    h.get('number') or 1)
        ok = False
        if card.cardtype == 'equip':
            # Equipment: an empty target simply equips
            try:
                ok, _ = game.can_use(p, card, [], as_card=card)
            except Exception:
                ok = False
        elif card.name in SELF_TARGET:
            # Peach / Wuzhong / Wine: target = self
            try:
                ok, _ = game.can_use(p, card, [p], as_card=card)
            except Exception:
                ok = False
        else:
            # Slash / trick: try each living opponent only (never empty - can_use is lax and misjudges)
            for q in game.alive_players():
                if q is p:
                    continue
                try:
                    ok_q, _ = game.can_use(p, card, [q], as_card=card)
                except Exception:
                    ok_q = False
                if ok_q:
                    ok = True
                    break
        legal.append(1 if ok else 0)
    return legal