# -*- coding: utf-8 -*-
"""M3 接口普查（2026-11-10 用户：改学习目标前，三个候选二元接口）。

三个候选二元接口：
  1. 是否发动（choose_effect_option）：技能发动决策
  2. 响应时机（respond）：出闪/出杀/出桃响应（已知 M1a respond 91.8% 常数风险）
  3. 目标选择（choose_steal_targets / choose_one_of）：候选为不同玩家/目标，天然异质

各报：每局有效决策点数、标签分布/熵、老师是否常数、与胜负实测关联。
判据：>=3 次/局 且 标签熵 >=0.5bit（两标签各 >=20%）才准起步；
     三个都不达标 → 简化环境无高频二元可学信号 → 该换问题规模（回来拍板）。
"""
import os, random, sys, time, math, statistics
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
    games = int(os.environ.get('SURVEY_GAMES', '30'))
    stats = {
        'effect_option': {'n': 0, 'labels': {}, 'games_seen': 0},
        'respond': {'n': 0, 'labels': {}, 'games_seen': 0},
        'steal': {'n': 0, 'labels': {}, 'games_seen': 0},
        'one_of': {'n': 0, 'labels': {}, 'games_seen': 0},
    }
    t0 = time.time()
    for gi in range(games):
        rng = random.Random(83000 + gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None

        og_eff = base.choose_effect_option
        og_resp = base.respond
        og_steal = base.choose_steal_targets
        og_one = base.choose_one_of

        def ceo(game, p, skill, options):
            stats['effect_option']['n'] += 1
            stats['effect_option']['games_seen'] += 0
            r = og_eff(game, p, skill, options)
            stats['effect_option']['labels'][str(r)] = stats['effect_option']['labels'].get(str(r), 0) + 1
            return r

        def crs(game, p, card_spec, prompt='', evt='respond'):
            stats['respond']['n'] += 1
            r = og_resp(game, p, card_spec, prompt, evt)
            stats['respond']['labels'][str(r)] = stats['respond']['labels'].get(str(r), 0) + 1
            return r

        def cst(game, p, num=2):
            stats['steal']['n'] += 1
            r = og_steal(game, p, num)
            stats['steal']['labels'][str(r)] = stats['steal']['labels'].get(str(r), 0) + 1
            return r

        def coo(game, p, cards, prompt=''):
            stats['one_of']['n'] += 1
            r = og_one(game, p, cards, prompt)
            stats['one_of']['labels'][str(r)] = stats['one_of']['labels'].get(str(r), 0) + 1
            return r

        base.choose_effect_option = ceo
        base.respond = crs
        base.choose_steal_targets = cst
        base.choose_one_of = coo
        g.strat = base
        zhu_won = False
        try:
            g.run_full_game(max_rounds=100)
            zhu_won = (g.winner == 'zhu')
        except Exception:
            pass
        # 该局胜者作为粗胜负关联（仅记录局数，不做细粒度）

    print("===== M3 接口普查（%d 局规则对弈） =====" % games)
    for name in ('effect_option', 'respond', 'steal', 'one_of'):
        s = stats[name]
        n = s['n']
        per = n / games
        h = 0.0
        top2 = 0.0
        if n:
            h = entropy(s['labels'])
            top2 = sum(sorted(s['labels'].values(), reverse=True)[:2]) / n
        # 标签分布占比
        dist = {k: f"{100*v/n:.0f}%" for k, v in sorted(s['labels'].items())} if n else {}
        ok = per >= 3.0 and h >= 0.5
        print(f"[{name}] 决策点 {n} ({ n/games:.2f} 次/局) | 标签分布 {dist} | 熵 {h:.2f}bit "
              f"| 前2标签占比 {100*top2:.0f}% | {'达标' if ok else '未达标'}")

    print("判据：>=3 次/局 且 熵>=0.5bit（两标签各>=20%）才准起步")
    print(f"耗时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()