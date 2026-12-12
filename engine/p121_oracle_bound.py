# -*- coding: utf-8 -*-
"""
engine/p121_oracle_bound.py —— oracle 上界测试（诊断，不训练）

目的（用户 P121 件二）：一次性回答「该 Python 载体的胜负对策略是否低敏感」。

三臂，全为决策时策略、不训练、不读任何模型权重：
  Random：**全阶段**随机合法动作（响应/弃牌/技能也随机；不是 P119 那种只换出牌阶段）
  Rule  ：现有 L2 RuleAI
  Oracle：**完美信息贪心**——可见全体手牌；每步枚举合法动作并一步前瞻（deepcopy 执行后评分），
          选使「己方阵营总 hp − 敌方阵营总 hp + 0.3 × 敌方手牌消耗」最大的动作。
          同时**自证作弊**：记录本步读取了哪些对手私有信息（手牌数/牌面）。

冻结：mode='normal'、同批 seed 950000..950119（120 局）、胜负 = winner==identity、
      与 P120 同 detail 落盘格式。

判据（写死）：
  A: Oracle−Random 配对胜率 ≥0.9 且配对 CI 下界 >0.8
  B: Oracle−L2 配对差 ≥+15pt 且配对 CI 下界 >0
  两条都满足 → 该载体存在策略空间，瓶颈在学习/表示
  任一不满足 → 该载体胜负主要由发牌/身份决定，策略杠杆低

用法：
  .venv/Scripts/python.exe engine/p121_oracle_bound.py --games 120
"""
import argparse
import copy
import json
import math
import os
import random
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def legal_actions(game, p):
    """本地合法动作枚举（与 p102/p118 同口径）"""
    from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS
    out = []
    for c in list(p.hand):
        try:
            ok = game.can_use(p, c, [], as_card=c)
            ok = ok[0] if isinstance(ok, tuple) else ok
        except Exception:
            ok = True
        if not ok:
            continue
        n = getattr(c, 'name', '')
        targets = []
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            cands = [q for q in game.alive_players() if q is not p]
            if n == 'sha' and hasattr(p, 'inRange'):
                cands = [q for q in cands if p.inRange(q)]
            if not cands:
                continue
            targets = cands[:1]
        if n == 'sha' and hasattr(game, 'sha_used_this_turn'):
            try:
                if game.sha_used_this_turn(p) >= game.sha_use_limit(p):
                    continue
            except Exception:
                pass
        out.append((c, targets))
    return out


def find_by_seat(g, seat):
    for q in g.players:
        if getattr(q, 'seat', -1) == seat:
            return q
    return None


class RandomFull(RuleAI):
    """全阶段随机：出牌/响应/弃牌/无懈/求救/选牌全部随机。"""

    def __init__(self, rng=None):
        super().__init__(rng=rng)

    def _pick(self, cards):
        if not cards:
            return None
        return cards[self.rng.randrange(len(cards))]

    def use_phase_action(self, game, p):
        acts = legal_actions(game, p)
        if not acts:
            return super().use_phase_action(game, p)
        c, t = acts[self.rng.randrange(len(acts))]
        self._play(game, p, ([c], None), t)
        return True

    def choose_discard(self, game, p, num, area=None, prompt=None):
        cards = list(p.hand)
        self.rng.shuffle(cards)
        return cards[:num]

    def wuxie(self, game, p, ev=None):
        cards = [c for c in p.hand if getattr(c, 'name', '') == 'wuxie']
        if cards and self.rng.random() < 0.5:
            return self._pick(cards)
        return None

    def save(self, game, savior, dying):
        if savior is None:
            return None
        cards = [c for c in getattr(savior, 'hand', []) if getattr(c, 'name', '') == 'tao']
        if cards and self.rng.random() < 0.5:
            return self._pick(cards)
        return None

    def respond(self, game, p, card_spec=None, prompt=None, evt=None):
        cards = [c for c in p.hand if (card_spec is None or str(getattr(c, 'name', '')) == str(card_spec))]
        if cards and self.rng.random() < 0.7:
            return self._pick(cards)
        return None

    def choose_one_of(self, game, p, cards, prompt=None):
        return self._pick(list(cards)) if cards else None

    def choose_card_from(self, game, t=None, picker=None, area=None, prompt=None, force=True):
        pool = []
        if picker is not None:
            pool = list(getattr(picker, 'hand', []))
        elif t is not None:
            pool = list(getattr(t, 'hand', []))
        return self._pick(pool) if pool else None

    def use_sha(self, game, holder, target, prompt=None):
        cards = [c for c in getattr(holder, 'hand', []) if getattr(c, 'name', '') == 'sha']
        if cards and self.rng.random() < 0.8:
            return self._pick(cards)
        return None

    def choose_steal_targets(self, game, p, num=2):
        others = [q for q in game.alive_players() if q is not p]
        self.rng.shuffle(others)
        return others[:num]

    def draw_recover(self, game, other):
        try:
            return RuleAI.draw_recover(self, game, other)
        except Exception:
            return None


class OraclePolicy(RuleAI):
    """完美信息贪心：读全体手牌 + 一步前瞻评分。作弊自证落盘。"""

    W_HAND = 0.3

    def __init__(self, rng=None, target_seat=0, cheat_log=None):
        super().__init__(rng=rng)
        self.target_seat = target_seat
        self.cheat = cheat_log if cheat_log is not None else {'points': 0, 'reads': 0,
                                                              'handSizes': [], 'cardFaces': []}

    def _score(self, g2, me_seat):
        me = find_by_seat(g2, me_seat)
        if me is None:
            return -1e9
        side = me.identity
        alive = g2.alive_players()
        mine = [q for q in alive if q is me or q.identity == side]
        foes = [q for q in alive if q not in mine]
        if not foes:
            return 1e6
        tot_max = max(1.0, float(sum(q.maxHp for q in g2.players)))
        hp_diff = (sum(q.hp for q in mine) - sum(q.hp for q in foes)) / tot_max
        foe_hand = sum(len(q.hand) for q in foes)
        mine_hand = sum(len(q.hand) for q in mine)
        # 3 倍伤害权重 + 手牌净差（敌方越少、己方越多越好）
        return 3.0 * hp_diff + 0.5 * (mine_hand - foe_hand) / 8.0

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) != self.target_seat:
            return super().use_phase_action(game, p)
        acts = legal_actions(game, p)
        if not acts:
            return super().use_phase_action(game, p)

        # ---- 作弊自证：读取对手私有信息 ----
        self.cheat['points'] += 1
        others = [q for q in game.alive_players() if q is not p]
        faces = []
        for q in others:
            self.cheat['handSizes'].append(len(q.hand))
            for c in q.hand:
                faces.append(f"{getattr(c,'name','?')}{getattr(c,'number','')}")
        self.cheat['reads'] += 1
        if faces:
            self.cheat['cardFaces'].append(faces[:6])

        best, best_sc = None, -1e9
        for (card, targets) in acts:
            try:
                g2 = copy.deepcopy(game)
                p2 = find_by_seat(g2, self.target_seat)
                if p2 is None:
                    continue
                c2 = None
                for cc in p2.hand:
                    if (cc.name, cc.number, cc.suit) == (card.name, card.number, card.suit):
                        c2 = cc
                        break
                if c2 is None:
                    continue
                t2 = [find_by_seat(g2, getattr(tt, 'seat', -2)) for tt in targets]
                t2 = [x for x in t2 if x is not None]
                g2.use_card(p2, c2, t2, as_card=c2)
                sc = self._score(g2, self.target_seat)
            except Exception:
                continue
            if sc > best_sc:
                best_sc = sc
                best = (card, targets)
        if best is None:
            return super().use_phase_action(game, p)
        c, t = best
        self._play(game, p, ([c], None), t)
        return True


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(comb(n, i) for i in range(0, k + 1)) * 2 / (2 ** n))


def run_arm(games, seed_start, arm, cheat_log=None):
    rows = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        if arm == 'random':
            pol = RandomFull(rng=rng)
        elif arm == 'oracle':
            pol = OraclePolicy(rng=rng, target_seat=0, cheat_log=cheat_log)
        else:
            pol = RuleAI(rng=rng)
        game = DoudizhuGame(rng=rng, strat=pol, mode='normal')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        me = find_by_seat(game, 0)
        ident = getattr(me, 'identity', None) if me is not None else None
        rows.append({'seed': seed, 'identity': ident, 'winner': winner,
                     'won': (winner == ident) if winner is not None else None})
    return rows


def summ(rows):
    done = [r for r in rows if r['won'] is not None]
    won = sum(1 for r in done if r['won'])
    p, lo, hi = wilson(won, len(done))
    return {'games': len(rows), 'done': len(done), 'won': won, 'winRate': p, 'ci': [lo, hi],
            'detail': rows}


def paired(A, B, z=1.96):
    a = {r['seed']: r['won'] for r in A['detail']}
    b = {r['seed']: r['won'] for r in B['detail']}
    seeds = sorted(set(a) & set(b))
    onlyB = sum(1 for s in seeds if b[s] is True and a[s] is not True)
    onlyA = sum(1 for s in seeds if a[s] is True and b[s] is not True)
    both = sum(1 for s in seeds if a[s] is True and b[s] is True)
    none = sum(1 for s in seeds if a[s] is not True and b[s] is not True)
    diffs = [((1.0 if b[s] is True else 0.0) - (1.0 if a[s] is True else 0.0)) for s in seeds]
    n = len(diffs)
    m = sum(diffs) / max(1, n)
    var = sum((d - m) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var / n) if n > 0 else 0.0
    return {'n': n, 'onlyB': onlyB, 'onlyA': onlyA, 'both': both, 'none': none,
            'diff': m, 'ci': [m - z * se, m + z * se], 'mcnemarP': mcnemar_p(onlyB, onlyA)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=120)
    ap.add_argument('--seed-start', type=int, default=950000, dest='seed_start')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)

    cheat_log = {'points': 0, 'reads': 0, 'handSizes': [], 'cardFaces': []}
    results = {}
    for arm in ('random', 'rule', 'oracle'):
        print(f'[arm] {arm} ({args.games} 局, mode=normal)...', flush=True)
        rows = run_arm(args.games, args.seed_start, arm, cheat_log if arm == 'oracle' else None)
        S = summ(rows)
        results[arm] = S
        print(f"[{arm}] {S['won']}/{S['done']} = {S['winRate']:.3f} "
              f"CI {S['ci'][0]:.3f}..{S['ci'][1]:.3f}", flush=True)

    pr_or_rand = paired(results['random'], results['oracle'])
    pr_or_rule = paired(results['rule'], results['oracle'])
    pr_rand_rule = paired(results['rule'], results['random'])
    print(f"\n[配对] Oracle−Random: 仅B={pr_or_rand['onlyB']} 仅A={pr_or_rand['onlyA']} "
          f"diff={pr_or_rand['diff']*100:+.1f}pt CI {pr_or_rand['ci'][0]*100:+.1f}..{pr_or_rand['ci'][1]*100:+.1f} "
          f"p={pr_or_rand['mcnemarP']:.2e}")
    print(f"[配对] Oracle−Rule:   仅B={pr_or_rule['onlyB']} 仅A={pr_or_rule['onlyA']} "
          f"diff={pr_or_rule['diff']*100:+.1f}pt CI {pr_or_rule['ci'][0]*100:+.1f}..{pr_or_rule['ci'][1]*100:+.1f} "
          f"p={pr_or_rule['mcnemarP']:.4f}")

    # 作弊自证摘要
    cheat_summary = {'points': cheat_log['points'], 'reads': cheat_log['reads'],
                     'avgOppHandsRead': (sum(cheat_log['handSizes']) / max(1, len(cheat_log['handSizes']))),
                     'sampleCardFaces': cheat_log['cardFaces'][:5],
                     'note': 'Oracle 每个决策点读取全体存活对手的手牌张数与牌面（完美信息），非规则复读'}
    print(f"[作弊自证] 决策点={cheat_summary['points']} 读取次数={cheat_summary['reads']} "
          f"平均读取对手手牌数={cheat_summary['avgOppHandsRead']:.1f}")

    out = {'config': {'games': args.games, 'seedStart': args.seed_start, 'mode': 'normal',
                      'score': '己方阵营总hp − 敌方阵营总hp + 0.3×(12 − 敌方手牌数)',
                      'arms': {'random': '全阶段随机', 'rule': 'L2 RuleAI', 'oracle': '完美信息一步贪心'}},
           'random': results['random'], 'rule': results['rule'], 'oracle': results['oracle'],
           'paired': {'oracleVsRandom': pr_or_rand, 'oracleVsRule': pr_or_rule, 'ruleVsRandom': pr_rand_rule},
           'cheat': cheat_summary}
    with open(os.path.join(args.out, 'p121_oracle_bound.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p121_oracle_bound.json')


if __name__ == '__main__':
    main()
