# -*- coding: utf-8 -*-
"""M3 换环境预研 (2)：one_of 标签熵补测（2026-11-10 用户点名）。

one_of 2.10 次/局被「多类非二元」否掉是形式替代判据。改查：
- 标签分布 + 熵（判据：熵 >=0.5bit）
- 候选是否游戏效果等价（异牌同效果=假可分；同名牌不同上下文=误折叠）
判据：熵 >=0.5bit 且候选不等价 → one_of 是可用起步目标（之前属误否）；
      否则维持否定。
"""
import os, random, sys, math, statistics
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def entropy(counts):
    tot = sum(counts.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / tot
        if p > 0:
            h -= p * math.log2(p)
    return h


def main():
    games = int(os.environ.get('SURVEY_GAMES', '40'))
    stats = {'n': 0, 'labels': {}, 'spec_ent': {}, 'cand_sets': 0}
    for gi in range(games):
        rng = random.Random(86000 + gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.choose_one_of

        def coo(game, p, cards, prompt=''):
            stats['n'] += 1
            stats['cards_len'] = stats.get('cards_len', 0) + (len(cards) if cards else 0)
            # 标签：规则选了哪个（取牌名/数值签名）
            if cards:
                names = sorted(str(getattr(c, 'name', c)) for c in cards)
                stats['cand_sets'] += 1
                # 候选是否同名牌（游戏效果等价可能）
                uniq = set(names)
                if len(uniq) == 1:
                    key = 'ALL-SAME(%s)' % next(iter(uniq))
                else:
                    key = 'MIX(%d)' % len(uniq)
                stats['spec_ent'][key] = stats['spec_ent'].get(key, 0) + 1
            r = og(game, p, cards, prompt)
            # 关键：老师选的是第几张？恒选0 = 确定性/常数策略（伪熵根源）
            if cards is not None and len(cards) > 0:
                try:
                    c0 = cards[0]
                    same = (r is c0) or (getattr(r, 'name', None) == getattr(c0, 'name', None)
                                         and getattr(r, 'suit', None) == getattr(c0, 'suit', None)
                                         and getattr(r, 'number', None) == getattr(c0, 'number', None))
                except Exception:
                    same = False
                stats['labels']['pick0'] = stats['labels'].get('pick0', 0) + int(same)
                stats['labels']['pick_other'] = stats['labels'].get('pick_other', 0) + (0 if same else 1)
            rn = getattr(r, 'name', None) if r is not None else 'NONE'
            stats['labels'][str(rn)] = stats['labels'].get(str(rn), 0) + 1
            # 文件 debug：验证 label 写入
            with open('data_rl/oneof_debug.txt', 'a') as f:
                f.write('rn=%s labels=%d n=%d' % (str(rn), len(stats['labels']), stats['n']) + chr(10))
            return r
        base.choose_one_of = coo
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass

    n = stats['n']
    print("===== M3 预研 (2) one_of 标签熵（%d 局）=====" % games)
    print(f"决策点 {n} = {n/games:.2f} 次/局 | 累计 cards_len={stats.get('cards_len', 0)}")
    if not n:
        print("无样本"); return
    h = entropy(stats['labels'])
    top_labels = sorted(stats['labels'].items(), key=lambda x: -x[1])[:6]
    n_lab = len(stats['labels'])
    print("标签分布 top%s: %s（共 %d 类）" % (len(top_labels), str({k: round(100*v/n, 1) for k, v in top_labels}), n_lab))
    print("标签熵 H = %.2fbit %s" % (h, '(>=0.5 达标)' if h >= 0.5 else '(<0.5 不达标)'))
    # 候选组成
    se = stats['spec_ent']
    cs = stats['cand_sets']
    print("候选组成 %d 类: %s" % (len(se), str({k: round(100*v/cs, 1) for k, v in se.items()})))
    mix = se.get('MIX(2)', 0) + se.get('MIX(3)', 0) + se.get('MIX(4)', 0)
    print(f"候选内异牌占比（MIX 集计）≈ {100*mix/max(1, stats['cand_sets']):.0f}% "
          f"vs 同名牌占比 {100*se.get('ALL-SAME-like', 0)/max(1, stats['cand_sets']):.0f}%")
    print("判据：熵>=0.5 且候选不等价（MIX 高）→ one_of 可用；否则维持否定")
    if h >= 0.5:
        print("→ 熵达标；候选不等价占比需看 MIX 比例 → 可用性结论需候选不等价确认")
    else:
        print("→ 熵不达标 → one_of 维持否定（标签近乎常数）")


if __name__ == '__main__':
    main()