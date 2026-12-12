# -*- coding: utf-8 -*-
"""
engine/attitude.py - friend/foe affinity system (basis of AI decisions, ported from Noname get.attitude)

The basis of Noname's AI decisions: get.attitude(from, to) returns how much
"from" likes "to" (-10 ~ +10).
Baseline rules (doudizhu mode):
  - same camp (both landlords or both farmers) -> +10
  - opposing camp -> -10
  - self towards self -> +10 (treated as closest)

Noname's AI-optimisation mod hooks extra corrections (threat awareness and so
on) through modAttitudeFrom/modAttitudeTo; _patch_hooks wires those in once the
port is complete. This file pins down the baseline first.

Design:
  - attitude(game, from, to) -> int   core affinity (hooks come later)
  - is_friend(game, a, b) -> bool     convenience: attitude > 0
  - is_enemy(game, a, b)  -> bool     attitude < 0
  Replaces the hard-coded "identity != p.identity" scattered around.

Note: this does not change behaviour already validated by replay A/B - the
baseline is equivalent to the old hard-coding, only centralised and hookable.
"""


def attitude(game, from_, to):
    """Baseline affinity from `from_` towards `to`. Dou Dizhu edition of Noname rawAttitude."""
    if from_ is None or to is None:
        return 0
    if from_ is to:
        return 10
    # Dou Dizhu: same identity = teammate; different = hostile
    same = (from_.identity == to.identity)
    base = 10 if same else -10
    # TODO: the modAttitudeFrom/modAttitudeTo hooks from Noname's AI optimisation (wired in after extraction)
    return base


def is_friend(game, a, b):
    if a is None or b is None:
        return False
    return attitude(game, a, b) > 0


def is_enemy(game, a, b):
    if a is None or b is None:
        return False
    return attitude(game, a, b) < 0


def best_targets(game, player, predicate=None):
    """All hostile targets for `player`, most hostile first; optional predicate filter."""
    out = []
    for q in game.alive_players():
        if q is player:
            continue
        if is_enemy(game, player, q):
            if predicate is None or predicate(player, q):
                out.append(q)
    # Most hostile first: smallest attitude = -10 = most hostile
    out.sort(key=lambda q: attitude(game, player, q))
    return out


def teammates(game, player):
    """Surviving teammates of `player` (excluding self)."""
    return [q for q in game.alive_players()
            if q is not player and is_friend(game, player, q)]