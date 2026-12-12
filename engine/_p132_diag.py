# -*- coding: utf-8 -*-
"""P132 诊断：中和 RuleAI 的主公身份偏置后，规则AI自对弈阵营是否均衡。只读诊断，不改基线文件。"""
import sys, random
sys.path.insert(0, '.')
from collections import Counter
import engine.ai as A
from engine.ai import RuleAI
from engine.fullrule_gym import new_game
from engine.cards import Card as C
from engine import ai_rules as R
from engine import skills as S

orig_sha = A.RuleAI._sha_targets

def neutral_sha(self, game, p):
    es = self._enemies(game, p)
    out = []
    sample = C('sha', 'spade', 5)
    for q in es:
        if not p.inRange(q) or S.invalid_target(game, p, q):
            continue
        if R.cannot_damage(game, p, q, sample):
            continue
        out.append(q)
    out.sort(key=lambda q: -R.sha_target_score(p, q, game))
    healers = [q for q in out if self._is_self_healer(q)]
    return healers if healers else out

def run(neutral, n=200):
    A.RuleAI._sha_targets = neutral_sha if neutral else orig_sha
    campwin = Counter()
    for s in range(900000, 900000 + n):
        g = new_game(s, 4, deck_kind='full')
        pool = ['zhu', 'zhong', 'fan', 'fan']
        random.Random(s + 7777).shuffle(pool)
        for pl, ident in zip(g.players, pool):
            pl.identity = ident
            pl.camp = 'zhu' if ident in ('zhu', 'zhong') else 'fan'
        g.strat = RuleAI(rng=random.Random(s))
        g.phaseLoop(max_rounds=40)
        if not g.over:
            g.check_result()
        campwin[g.winner] += 1
    return campwin

if __name__ == '__main__':
    for neutral in (False, True):
        c = run(neutral)
        print(f'neutral_sha_target={neutral}: fan={c["fan"]}/200 zhu={c["zhu"]}/200')
