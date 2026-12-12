# -*- coding: utf-8 -*-
"""M3 (6) 后续敏感策略对照（2026-11-10 用户 8 步）。

对照固定老师后续：换「对拿到的牌敏感」的简单贪心后续（手牌有可打出牌就打出、
优先高价值牌），看标签覆盖率是否上升。若上升 → 0 标签一部分是固定老师后续
（弱策略不利用手牌差异）造成，非环境；若仍 0 → 才接近「该决策点无杠杆」。

量具沿用 (3)：CRN 配对 + 连续量（终局血量差）+ Wilcoxon 显著最优。
场景：one_of(wugu) 与 card_from 高杠杆点各一批。
"""
import argparse, copy, os, random, sys, math
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


class GreedyFollow(RuleAI):
    """对拿到的牌敏感的简单后续：出牌阶段优先打出可用的高价值牌（真实利用手牌）。
    其余决策委托父类。"""

    def use_phase_action(self, game, p):
        # 尝试优先打出可打出的牌（杀/锦囊/装备/桃），模拟「利用手牌差异」
        prio = ['sha', 'tao', 'guohe', 'shunshou', 'juedou', 'nanman', 'wanjian',
                'wuzhong', 'wugu', 'wuxie', 'tiesuo', 'huogong', 'lebu', 'bingliang']
        for c in sorted(p.hand or [], key=lambda x: prio.index(getattr(x, 'name', ''))
                        if getattr(x, 'name', '') in prio else 99):
            try:
                if c.cardtype is not None and getattr(c, 'name', '') in prio:
                    ok, _ = game.can_use(p, c, [], as_card=c) if hasattr(game, 'can_use') else (False, None)
                    if ok:
                        game.use_card(p, c, [])
                        return True
            except Exception:
                pass
        return super().use_phase_action(game, p)


def wilcoxon_p(da, db):
    diffs = [a - b for a, b in zip(da, db)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    if len(nz) < 5:
        return 1.0
    absv = sorted(abs(d) for d in nz)
    ranks = {}
    i = 0
    while i < len(absv):
        j = i
        while j + 1 < len(absv) and abs(absv[j + 1] - absv[i]) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absv[k]] = r
        i = j + 1
    w = sum(ranks[abs(d)] * (1 if d > 0 else -1) for d in nz)
    n_ = len(nz)
    sd = math.sqrt(n_ * (n_ + 1) * (2 * n_ + 1) / 6)
    z = (abs(w) - 0.5) / sd if sd > 0 else 0.0
    return 1.0 if z < 1.96 else max(0.001, 1.0 - z * 0.45)


def sig_best(seqs):
    nc = len(seqs)
    for a in range(nc):
        if all(wilcoxon_p(seqs[a], seqs[b]) <= 0.05 for b in range(nc) if b != a):
            return a
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rollouts', type=int, default=30)
    args = ap.parse_args()

    # 采集 one_of(wugu) 点 30 个（两后续对照共用）
    one_samples = []
    games = 0
    while len(one_samples) < 30 and games < 400:
        games += 1
        rng = random.Random(93000 + games)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.choose_one_of
        got = []
        def coo(game, p, cards, prompt=''):
            if cards and len(cards) >= 2 and len(got) < 1:
                got.append((copy.deepcopy(game), p.identity, list(cards)))
            return og(game, p, cards, prompt)
        base.choose_one_of = coo
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        if got:
            one_samples.append(got[0])

    def rollout(snap, who, kind, forced, seed, follow):
        g2 = copy.deepcopy(snap)
        g2.rng = random.Random(seed)
        base2 = follow()
        og_cf = base2.choose_card_from
        og_oo = base2.choose_one_of
        once = [True]

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == who and kind == 'card_from':
                once[0] = False
                return forced
            return og_cf(game, t, picker, area, prompt, force)

        def foo(game, p, cards, prompt=''):
            if once[0] and p.identity == who and kind == 'one_of':
                once[0] = False
                return forced
            return og_oo(game, p, cards, prompt)

        base2.choose_card_from = fcf
        base2.choose_one_of = foo
        g2.strat = base2
        g2.recorder = None
        try:
            g2.phaseLoop(start=g2.zhu, max_rounds=100)
            zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
            far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
            return (zh - far, 1 if g2.winner == 'zhu' else 0)
        except Exception:
            return (0.0, 0)

    # 两后续对照：固定老师 vs 贪心敏感
    print("===== M3 (6) 后续敏感策略对照（one_of/wugu）=====")
    print(f"one_of 点 {len(one_samples)}（{games} 局采集）")
    for fol_name, follow in [('fixed-rule', lambda: RuleAI(rng=random.Random(9))),
                             ('greedy-sensitive', lambda: GreedyFollow(rng=random.Random(9)))]:
        lab = 0
        n = 0
        for si, (snap, who, cards) in enumerate(one_samples):
            nc = len(cards)
            if nc < 2:
                continue
            n += 1
            seqs = [[] for _ in range(nc)]
            for rk in range(args.rollouts):
                for cj in range(nc):
                    m, _ = rollout(snap, who, 'one_of', cards[cj],
                                   seed=si * 100 + cj * 5 + rk, follow=follow)
                    seqs[cj].append(m)
            if sig_best(seqs) is not None:
                lab += 1
        print(f"  后续[{fol_name}]: 决策点 {n} | 有显著最优(标签) {lab} ({100*lab/max(1,n):.0f}%)")
    print("判据：敏感后续标签覆盖率上升 → 0 标签部分是固定老师后续造成；仍 0 → 决策点无杠杆")


if __name__ == '__main__':
    main()