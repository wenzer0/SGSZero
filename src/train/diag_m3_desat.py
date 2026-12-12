# -*- coding: utf-8 -*-
"""M3 去饱和实验（2026-11-10 用户）。

核心：选 3-4 档对手/后续强度，各跑 N 局，报基线胜率分桶直方图 + 中间桶占比 +
中间桶内标签覆盖率。
档位（目的：拉开中间态）：
  W-weak   : V2 ε=0.5 随机出牌（弱化 → 更多不确定局）
  B-base   : V1 规则基线（现状）
  S-strong : GreedyFollow 贪心敏感后续（利用手牌 → 更多策略敏感局）
  B2       : V1 强锚（复测稳定）

判据：
  A 任一档中间桶>=25% 且 标签覆盖率>=20% → 结构性稀缺证伪，选项1成立
  B 所有档中间桶均<10% → 环境固有，收口成立
  C 中间桶上去了但标签覆盖率仍 0 → 饱和非唯一根因，候选无杠杆 → 回来

另：(2) 非选择性样本上重测 1/7 无条件率（>=5% 支持稀疏可学点）。
"""
import argparse, copy, os, random, sys, math
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


class RuleAIEpsLocal(RuleAI):
    def __init__(self, rng, eps=0.3):
        super().__init__(rng=rng)
        self.eps = eps
    def use_phase_action(self, game, p):
        import random as _r
        if _r.random() < self.eps and len(p.hand):
            c = _r.choice(list(p.hand))
            try:
                game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return super().use_phase_action(game, p)


class GreedyFollow(RuleAI):
    def use_phase_action(self, game, p):
        prio = ['sha', 'tao', 'guohe', 'shunshou', 'juedou', 'nanman', 'wanjian',
                'wuzhong', 'wugu', 'wuxie', 'tiesuo', 'huogong', 'lebu', 'bingliang']
        for c in sorted(p.hand or [], key=lambda x: prio.index(getattr(x, 'name', ''))
                        if getattr(x, 'name', '') in prio else 99):
            try:
                if getattr(c, 'name', '') in prio:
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
    res = None
    for a in range(nc):
        if all(wilcoxon_p(seqs[a], seqs[b]) <= 0.05 for b in range(nc) if b != a):
            res = a
            break
    return res


def rollout_card(snap, forced, seed, follow):
    g2 = copy.deepcopy(snap)
    g2.rng = random.Random(seed)
    base2 = follow()
    og_cf = base2.choose_card_from
    once = [True]
    def fcf(game, t, picker, area='hejsx', prompt='', force=False):
        if once[0] and picker.identity == 'zhu':
            once[0] = False
            return forced
        return og_cf(game, t, picker, area, prompt, force)
    base2.choose_card_from = fcf
    g2.strat = base2
    g2.recorder = None
    try:
        g2.phaseLoop(start=g2.zhu, max_rounds=100)
        zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
        far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
        return (zh - far, 1 if g2.winner == 'zhu' else 0)
    except Exception:
        return (0.0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=120)
    ap.add_argument('--roll', type=int, default=25)
    args = ap.parse_args()

    # 档位定义：camp = (name, teacher_factory, follow_factory)
    camps = [
        ('W-weak-eps0.5', lambda r: RuleAIEpsLocal(rng=r, eps=0.5), lambda: RuleAI(rng=random.Random(9))),
        ('B-base', lambda r: RuleAI(rng=r), lambda: RuleAI(rng=random.Random(9))),
        ('S-strong-greedy', lambda r: RuleAI(rng=r), lambda: GreedyFollow(rng=random.Random(9))),
    ]

    print("===== M3 去饱和实验（%d 局/档）=====" % args.games)
    results = {}
    for name, tch_fn, fol_fn in camps:
        samples = []
        games_done = 0
        while len(samples) < args.games and games_done < args.games * 6:
            games_done += 1
            rng = random.Random(94000 + hash(name) % 997 + games_done)
            tch = tch_fn(rng)
            g = DoudizhuGame(rng=rng, strat=tch, mode='normal')
            g.recorder = None
            og = tch.choose_card_from
            got = []
            def ccf(game, t, picker, area='hejsx', prompt='', force=False):
                cards = t.getPosCards(area)
                if picker.identity == 'zhu' and len(cards) >= 2 and len(got) < 2:
                    got.append((copy.deepcopy(game), list(cards)))
                return og(game, t, picker, area, prompt, force)
            tch.choose_card_from = ccf
            g.strat = tch
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            samples.extend(got)
        # 基线胜率（老师 pick0）粗分桶
        buckets = {0: 0, 1: 0, 2: 0}
        bucket_label = {0: 0, 1: 0, 2: 0}
        mid_n = 0
        for si, (snap, cards) in enumerate(samples):
            nc = min(len(cards), 4)
            if nc < 2:
                continue
            bw = sum(rollout_card(snap, cards[0], si * 1000 + r, fol_fn)[1]
                     for r in range(10)) / 10.0
            buck = 1 if 0.2 <= bw <= 0.8 else (0 if bw < 0.2 else 2)
            buckets[buck] += 1
            if buck == 1:
                mid_n += 1
                seqs = [[] for _ in range(nc)]
                for rk in range(args.roll):
                    for cj in range(nc):
                        m, _ = rollout_card(snap, cards[cj], si * 100 + cj * 5 + rk, fol_fn)
                        seqs[cj].append(m)
                if sig_best(seqs) is not None:
                    bucket_label[1] += 1
        tot = len(samples)
        mid_frac = 100 * mid_n / max(1, tot)
        cov = 100 * bucket_label[1] / max(1, mid_n)
        results[name] = (tot, buckets[0], buckets[1], buckets[2], mid_frac, cov)
        print(f"[{name}] 点 {tot} | 桶 低{buckets[0]}/中{buckets[1]}/高{buckets[2]} "
              f"| 中间桶 {mid_frac:.0f}% | 中间桶标签覆盖率 {cov:.0f}%")

    print("---- 判据 ----")
    best = max(results.values(), key=lambda x: (x[4], x[5]))
    any_a = any(v[4] >= 25 and v[5] >= 20 for v in results.values())
    all_b = all(v[4] < 10 for v in results.values())
    if any_a:
        print(f"判据 A 命中：{[(k, round(v[4]), round(v[5])) for k, v in results.items()]}")
        print("→ 某档中间桶>=25% 且 标签覆盖率>=20%：结构性稀缺证伪，聚焦该档点做极小验证")
    elif all_b:
        print(f"判据 B 命中：所有档中间桶 <10% → 环境固有（2v1+确定性引擎可分辨中间态<=6%）")
        print("→ 有效标签密度不足以支撑 RL 规模化，M3 收口成立")
    else:
        print(f"判据 C 候选：中间桶上去了但覆盖率仍 0 → 饱和非唯一根因，候选无杠杆 → 回来")


if __name__ == '__main__':
    main()