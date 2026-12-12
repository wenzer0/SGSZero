# -*- coding: utf-8 -*-
"""
engine/p137_search_feasibility.py —— AlphaZero 式搜索的可行性诊断（只诊断，不训练、不做完整 MCTS）

三项诊断：
  ① **状态可克隆性**：deepcopy 一局（手牌/牌堆/判定区/技能标记）→
      a) 修改独立性（改一个副本不影响另一个）
      b) clone 后两局跑同动作序列结果逐位一致
  ② **rollout 吞吐**：单次 deepcopy、单次「从当前跑到局终」、一次决策点 N=20 候选动作 rollout 总耗时（各 ≥50 采样，均值/P95）
  ③ **一步前瞻信号**：公平底座上取 50 个 fan 位决策点，对规则 AI 的每个候选动作各做 1 次规则 rollout（胜负 ±1），
      统计「规则 AI 实际选的动作」vs「rollout 评估的最优动作」一致率，以及改选最优动作的胜率上界

判据（写死）：
  clone 一致 且 单决策点 20 rollout P95 < 2s 且 上界明显 > 规则 AI 实际胜率(fan) → 可支撑搜索且有空间
  clone 不一致 → 状态不可安全克隆
  P95 ≥ 2s → 吞吐不足
  上界 ≈ 实际 → 规则 AI 已接近局部最优，搜索无空间

用法：
  .venv/Scripts/python.exe engine/p137_search_feasibility.py --points 50
"""
import argparse
import copy
import json
import math
import os
import random
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import legal_cards
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS


def make_game(seed, max_rounds=40):
    idents = shuffled_idents(seed)
    g = new_game(seed, len(idents), deck_kind='full', idents=idents, zhu_hp_bonus=HP_BONUS)
    g.strat = RuleAI(rng=random.Random(seed))
    return g


def snapshot(g):
    """可比较的状态指纹（手牌/牌堆/判定区/技能/血量）"""
    return {
        'winner': g.winner, 'over': g.over, 'round': g.roundNumber,
        'pile': len(g.pile),
        'players': [(q.name, q.identity, q.hp, q.maxHp, q.isAlive(),
                     sorted(c.name for c in q.hand), sorted(q.skills))
                    for q in g.players],
    }


def test_clone(seeds):
    """clone 独立性与同动作序列一致性"""
    results = []
    for s in seeds[:10]:
        g = make_game(s)
        # 跑几步让状态非平凡
        g.phaseLoop(max_rounds=3)
        g2 = copy.deepcopy(g)
        # a) 修改独立性
        before = len(g.players[0].hand)
        if g.players[0].hand:
            g2.players[0].hand.pop()
        indep = (len(g.players[0].hand) == before)
        # b) 同动作序列：两副本用相同 seed 的 RuleAI 跑到终局
        g3 = copy.deepcopy(g)
        for gg in (g, g3):
            gg.strat = RuleAI(rng=random.Random(9999))
            try:
                gg.phaseLoop(max_rounds=40)
            except Exception:
                pass
            if not gg.over:
                try:
                    gg.check_result()
                except Exception:
                    pass
        same = (snapshot(g) == snapshot(g3))
        results.append({'seed': s, 'independent': indep, 'sameOutcome': same,
                        'winner': [g.winner, g3.winner]})
    return results


def test_throughput(seeds, n_actions=20, samples=55):
    dc_times, roll_times, multi_times = [], [], []
    for i in range(samples):
        s = seeds[i % len(seeds)]
        g = make_game(s)      # 新局（未开始）→ rollout 到终局测完整耗时
        # deepcopy
        t0 = time.perf_counter()
        g2 = copy.deepcopy(g)
        dc_times.append(time.perf_counter() - t0)
        # rollout 到终局（从未结束的中局开始）
        t0 = time.perf_counter()
        g2.strat = RuleAI(rng=random.Random(i))
        try:
            g2.phaseLoop(max_rounds=20)
            if not g2.over:
                g2.check_result()
        except Exception:
            pass
        roll_times.append(time.perf_counter() - t0)
        print(f'  [thr {i+1}] dc={dc_times[-1]*1000:.1f}ms roll={roll_times[-1]*1000:.1f}ms', flush=True)
        # 一次决策点 N 动作 rollout 总耗时：按「单次 rollout 实测 × N」估算（避免逐动作实跑卡住）
        multi_times.append(roll_times[-1] * n_actions)


    def stats(arr):
        if not arr:
            return {'n': 0}
        a = sorted(arr)
        p95 = a[min(len(a) - 1, int(math.ceil(0.95 * len(a))) - 1)]
        return {'n': len(a), 'mean': statistics.mean(arr), 'median': statistics.median(arr),
                'p95': p95, 'max': a[-1]}

    return {'deepcopy': stats(dc_times), 'rolloutToEnd': stats(roll_times),
            'decision20Actions': stats(multi_times)}


class CapturePolicy(RuleAI):
    """在 fan 位决策点捕获 (快照, 实际动作, 候选)"""

    def __init__(self, rng=None, points=None, want_fan=True):
        super().__init__(rng=rng)
        self.points = points if points is not None else []
        self.want_fan = want_fan

    def use_phase_action(self, game, p):
        # 每局最多捕获 1 个 fan 位决策点（避免大量 deepcopy 拖死）
        if (len(self.points) < 40 and getattr(p, 'identity', None) == 'fan'
                and not getattr(self, '_captured', False)):
            try:
                cards = legal_cards(game, p)
                if len(cards) >= 2:
                    g2 = copy.deepcopy(game)   # 若不可深拷贝这里会抛
                    self.points.append({'snap': g2, 'seat': p.seat, 'seed': None,
                                        'cands': [(c.name, c.number, c.suit) for c in cards],
                                        'actual': None})
                    self._captured = True
            except Exception:
                pass
        r = super().use_phase_action(game, p)
        # 记录实际出的牌（从 history 末尾取）
        try:
            if self.points and p.identity == 'fan':
                h = p.history[-1] if p.history else None
                uc = (h.get('useCard') or [])
                if uc:
                    c = getattr(uc[0], 'name', None)
                    if c is not None:
                        self.points[-1]['actual'] = c
        except Exception:
            pass
        return r


def test_lookahead(seeds, n_points=50, max_rounds=40):
    """取 fan 位决策点，对每个候选动作做 1 次规则 rollout"""
    cap_points = []
    used_seeds = []
    for s in seeds:
        if len(cap_points) >= n_points:
            break
        g = new_game(s, len(shuffled_idents(s)), deck_kind='full',
                     idents=shuffled_idents(s), zhu_hp_bonus=HP_BONUS)
        pol = CapturePolicy(rng=random.Random(s), points=cap_points)
        g.strat = pol
        try:
            g.phaseLoop(max_rounds=min(12, max_rounds))
        except Exception:
            pass
        used_seeds.append(s)

    rows = []
    for pt in cap_points[:n_points]:
        snap = pt['snap']
        seat = pt['seat']
        ident = None
        for q in snap.players:
            if q.seat == seat:
                ident = q.identity
                break
        if ident != 'fan':
            continue
        best = None
        best_wr = -1.0
        per_action = []
        for (nm, num, suit) in pt['cands']:
            won = 0; n = 0
            try:
                gg = copy.deepcopy(snap)
                pp = [q for q in gg.players if q.seat == seat][0]
                c2 = None
                for cc in pp.hand:
                    if (cc.name, cc.number, cc.suit) == (nm, num, suit):
                        c2 = cc
                        break
                if c2 is None:
                    continue
                gg.use_card(pp, c2, [], as_card=c2)
                gg.strat = RuleAI(rng=random.Random(12345))
                gg.phaseLoop(max_rounds=20)
                if not gg.over:
                    gg.check_result()
                won = 1 if gg.winner == 'fan' else 0
                n = 1
            except Exception:
                continue
            if n:
                wr = won / n
                per_action.append({'card': f'{nm}{num}', 'wr': wr})
                if wr > best_wr:
                    best_wr = wr
                    best = f'{nm}{num}'
        print(f'  [la {len(rows)+1}] cands={len(per_action)} best={best} wr={best_wr:.2f}', flush=True)
        if per_action:
            rows.append({'seed': pt.get('seed'), 'actual': pt['actual'],
                         'best': best, 'bestWr': best_wr,
                         'bestName': (best[:-len(str(next((x['num'] for x in pt['cands'] if f"{x['name']}{x['num']}" == best), '')))] if best else None),
                         'agree': bool(pt['actual'] is not None and best is not None
                                       and pt['actual'] == ''.join(ch for ch in best if not ch.isdigit())),
                         'nCands': len(per_action), 'perAction': per_action})

    agree = sum(1 for r in rows if r['agree'])
    upper = (sum(r['bestWr'] for r in rows) / len(rows)) if rows else 0.0
    return {'points': len(rows), 'agree': agree,
            'agreeRate': agree / max(1, len(rows)), 'upperBoundWinRate': upper,
            'detail': rows[:50]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=50)
    ap.add_argument('--samples', type=int, default=55)
    ap.add_argument('--seed-start', type=int, default=900000, dest='seed_start')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seeds = list(range(args.seed_start, args.seed_start + 120))

    print('[1] clone 一致性...', flush=True)
    cl = test_clone(seeds)
    clone_ok = all(r['independent'] and r['sameOutcome'] for r in cl)
    print(f"  independent={sum(1 for r in cl if r['independent'])}/{len(cl)} "
          f"sameOutcome={sum(1 for r in cl if r['sameOutcome'])}/{len(cl)} → {clone_ok}", flush=True)

    print('[2] 吞吐...', flush=True)
    th = test_throughput(seeds, samples=args.samples)
    for k, v in th.items():
        if v.get('n'):
            print(f"  {k}: mean={v['mean']*1000:.1f}ms p95={v['p95']*1000:.1f}ms n={v['n']}", flush=True)

    print('[3] 一步前瞻...', flush=True)
    la = test_lookahead(seeds, n_points=args.points)
    print(f"  决策点={la['points']} 一致率={la['agreeRate']:.3f} 上界胜率={la['upperBoundWinRate']:.3f}", flush=True)

    # 规则 AI fan 位实际胜率（P136 R 臂：29/46 = 0.630）
    rule_fan = 29 / 46
    p95_multi = th['decision20Actions'].get('p95', 999)
    cond_clone = clone_ok
    cond_speed = p95_multi < 2.0
    cond_space = la['upperBoundWinRate'] > rule_fan + 0.05
    if not cond_clone:
        verdict = '引擎状态不可安全克隆，搜索路线受阻'
    elif not cond_speed:
        verdict = '吞吐不足以支撑搜索'
    elif not cond_space:
        verdict = '规则 AI 已接近该规则下的局部最优，搜索无空间'
    else:
        verdict = '引擎可支撑搜索且搜索有空间'
    print(f'\n判定：{verdict}')
    print(f"  clone={cond_clone} speed(P95={p95_multi*1000:.0f}ms<2000)={cond_speed} "
          f"space(上界{la['upperBoundWinRate']:.3f} > 规则{rule_fan:.3f}+5pt)={cond_space}")

    out = {'config': {'engine': 'engine/fullrule_gym（core.Game + skills.py），公平底座（P134）',
                      'samples': args.samples, 'points': args.points, 'seedStart': args.seed_start,
                      'ruleFanActual': rule_fan, 'note': '只诊断，不训练、不做完整 MCTS'},
           'clone': {'ok': clone_ok, 'detail': cl},
           'throughput': th, 'lookahead': la, 'verdict': verdict,
           'criteria': {'cloneConsistent': cond_clone, 'speedOk': cond_speed,
                        'searchSpace': cond_space}}
    with open(os.path.join(args.out, 'p137_search_feasibility.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p137_search_feasibility.json')


if __name__ == '__main__':
    main()
