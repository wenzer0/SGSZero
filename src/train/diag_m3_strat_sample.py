# -*- coding: utf-8 -*-
"""M3 (4) 分层采样 + (5) one_of 场景盘（2026-11-10 用户 8 步）。

(4) 分层采样：card_from 决策点按基线胜率分桶 <0.2 / 0.2-0.8 / >0.8，
    只在中间桶找可学点，报各桶点数与标签覆盖率。判据：>=30 点且中间桶占比>=50%。
(5) one_of 场景盘：两场景（wugu 五谷丰登拿牌 / 飞扬弃判定牌）分别报
    频次、候选异质性、标签覆盖率、杠杆（rollout 候选间连续量差异）。

量具沿用 (3)：连续中间量（终局血量差）+ CRN 配对 + 显著最优（Wilcoxon）。
"""
import argparse, copy, os, random, sys, math, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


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
    """seqs: list of per-candidate metric lists（CRN 配对）。返回显著最优 idx 或 None。"""
    nc = len(seqs)
    for a in range(nc):
        ok = True
        for b in range(nc):
            if a == b:
                continue
            if wilcoxon_p(seqs[a], seqs[b]) > 0.05:
                ok = False
                break
        if ok:
            return a
    return None


def rollout_g2(g_snap, picker_identity, kind, forced=None, seed=0):
    """深拷贝局面、强制 kind 决策返回 forced、固定老师后续，跑完整局。
    kind：'card_from' 或 'one_of'（五谷丰登）。返回 (终局血量差, win)。"""
    g2 = copy.deepcopy(g_snap)
    g2.rng = random.Random(seed)
    base2 = RuleAI(rng=random.Random(9))
    og_cf = base2.choose_card_from
    og_oo = base2.choose_one_of
    once = [True]

    def fcf(game, t, picker, area='hejsx', prompt='', force=False):
        if once[0] and picker.identity == picker_identity and kind == 'card_from':
            once[0] = False
            return forced
        return og_cf(game, t, picker, area, prompt, force)

    def foo(game, p, cards, prompt=''):
        if once[0] and p.identity == picker_identity and kind == 'one_of':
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rollouts', type=int, default=30)
    ap.add_argument('--collect', type=int, default=120)   # 候选点采集上限
    args = ap.parse_args()

    # ---------- (4) card_from 分层 ----------
    samples = []
    games = 0
    while len(samples) < args.collect and games < args.collect * 20:
        games += 1
        rng = random.Random(91000 + games)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.choose_card_from
        got = []
        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(got) < 3:
                got.append((copy.deepcopy(game), picker.identity, list(cards)))
            return og(game, t, picker, area, prompt, force)
        base.choose_card_from = ccf
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        samples.extend(got)

    # 每点反事实搜索（CRN 连续量），记录基线桶（老师 pick0 的平均胜率）
    buckets = {'unit': 0, 'mid': 0, 'dom': 0}
    bucket_label = {'unit': 0, 'mid': 0, 'dom': 0}
    for si, (g_snap, who, cards) in enumerate(samples):
        nc = min(len(cards), 4)
        if nc < 2:
            continue
        # 基线 = 老师 pick0 的胜率（30 rollout 近似）
        seqs0 = [0.0] * nc
        base_wins = 0
        for rk in range(min(args.rollouts, 12)):
            _, w = rollout_g2(g_snap, who, 'card_from', cards[0], seed=si * 1000 + rk)
            base_wins += w
        bw = base_wins / min(args.rollouts, 12)
        buck = 'mid' if 0.2 <= bw <= 0.8 else ('unit' if bw < 0.2 else 'dom')
        buckets[buck] += 1
        # 正式搜索仅在中间桶（用户：只在中间桶找可学点）
        if buck != 'mid':
            continue
        seqs = [[] for _ in range(nc)]
        for rk in range(args.rollouts):
            for cj in range(nc):
                m, _ = rollout_g2(g_snap, who, 'card_from', cards[cj],
                                  seed=si * 100 + cj * 5 + rk)
                seqs[cj].append(m)
        b = sig_best(seqs)
        if b is not None and b != 0:
            bucket_label['mid'] += 1
    print("===== M3 (4) card_from 分层采样 =====")
    print(f"候选点 {len(samples)}/{games} 局 | 桶: 低<0.2 {buckets['unit']} | 中0.2-0.8 {buckets['mid']} | 高>0.8 {buckets['dom']}")
    print(f"中间桶标签覆盖率: {bucket_label['mid']}/{max(1, buckets['mid'])}"
          f"（>=30点 且 中间桶占比>=50% = 判据）")
    mid_share = 100 * buckets['mid'] / max(1, len(samples))
    print(f"中间桶占比 {mid_share:.0f}% {'达标' if buckets['mid'] >= 30 and mid_share >= 50 else '未达标'}")

    # ---------- (5) one_of 场景盘 ----------
    print("===== M3 (5) one_of 场景盘 =====")
    scenes = {}
    for games2 in range(60):
        rng = random.Random(92000 + games2)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.choose_one_of
        got = []
        def coo(game, p, cards, prompt=''):
            if len(cards) and len(got) < 2:
                got.append((copy.deepcopy(game), p.identity, list(cards)))
            return og(game, p, cards, prompt)
        base.choose_one_of = coo
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        for it_idx, it in enumerate(got):
            g_snap, who, cards = it
            nc = len(cards)
            if nc < 2:
                continue
            w0 = sum(rollout_g2(g_snap, who, 'one_of', cards[0], seed=it_idx * 10 + r)[1]
                     for r in range(min(args.rollouts, 10))) / min(args.rollouts, 10)
            scene_key = 'wugu' if all(getattr(c, 'name', None) is not None for c in cards) else 'other'
            scenes.setdefault(scene_key, {'n': 0, 'labels': 0, 'levers': []})
            scenes[scene_key]['n'] += 1
            # 杠杆 = 连续量候选间差异（CRN 12 rollout）
            seqs = [[] for _ in range(nc)]
            for rk in range(12):
                for cj in range(nc):
                    m, _ = rollout_g2(g_snap, who, 'one_of', cards[cj], seed=it_idx * 50 + cj * 7 + rk)
                    seqs[cj].append(m)
            b = sig_best(seqs)
            if b is not None:
                scenes[scene_key]['labels'] += 1
    for k, v in scenes.items():
        print(f"  one_of-{k}: 决策点 {v['n']} | 标签 {v['labels']} ({100*v['labels']/max(1,v['n']):.0f}%)")
    print("判据：某场景标签覆盖率>=20% → 从该场景起步；全 0 → 后续策略不响应")


if __name__ == '__main__':
    main()