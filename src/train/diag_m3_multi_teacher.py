# -*- coding: utf-8 -*-
"""M3 新环境预研 (3) 多策略对手采样（2026-11-10 用户，只回放不训练）。

对照：确定性老师（V1 规则）vs 多策略老师（V2 ε出牌 / V3 随机弃牌）。
各取 N 局，量：每局决策点数、各接口标签熵、有效带标签决策点/局，
与 0.18/局（card_from 分化点）对比。

判据（用户）：>=3/局 才值得投入换规模；若仍 <1，根因确在确定性老师，
换规则集白烧，该改的是信号来源（多策略对手/反事实搜索标签/非确定性策略池）。
"""
import os, random, sys, math, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def entropy(counts):
    tot = sum(counts.values())
    h = 0.0
    for c in counts.values():
        p = c / tot
        if p > 0:
            h -= p * math.log2(p)
    return h


def run_games(make_teacher, games, tag):
    stats = {'respond': {'n': 0, 'lbl': {}},
             'one_of': {'n': 0, 'lbl': {}},
             'steal': {'n': 0, 'lbl': {}},
             'eff_option': {'n': 0, 'lbl': {}}}
    for gi in range(games):
        rng = random.Random(87000 + gi)
        tch = make_teacher(rng)
        g = DoudizhuGame(rng=rng, strat=tch, mode='normal')
        g.recorder = None
        # 三个接口打点（标签=老师实际选择），复用上一轮正确的取牌方式
        og_r = tch.respond; og_o = tch.choose_one_of; og_s = tch.choose_steal_targets
        og_e = tch.choose_effect_option

        def wr(game, p, card_spec, prompt='', evt='respond'):
            need = card_spec.get('name') if isinstance(card_spec, dict) else card_spec
            has = any(c.name == need for c in p.hand)
            r = og_r(game, p, card_spec, prompt, evt)
            if has:  # 有效 respond 点（有牌可出）
                stats['respond']['n'] += 1
                stats['respond']['lbl'][str(r)] = stats['respond']['lbl'].get(str(r), 0) + 1
            return r

        def wo(game, p, cards, prompt=''):
            r = og_o(game, p, cards, prompt)
            stats['one_of']['n'] += 1
            rn = str(getattr(r, 'name', 'NONE') if r is not None else 'NONE')
            stats['one_of']['lbl'][rn] = stats['one_of']['lbl'].get(rn, 0) + 1
            return r

        def ws(game, p, num=2):
            r = og_s(game, p, num)
            stats['steal']['n'] += 1
            stats['steal']['lbl']['n%d' % len(r) if r else '0'] = \
                stats['steal']['lbl'].get('n%d' % len(r) if r else '0', 0) + 1
            return r

        def we(game, p, skill, options):
            r = og_e(game, p, skill, options)
            stats['eff_option']['n'] += 1
            stats['eff_option']['lbl'][str(r)] = stats['eff_option']['lbl'].get(str(r), 0) + 1
            return r

        tch.respond = wr
        tch.choose_one_of = wo
        tch.choose_steal_targets = ws
        tch.choose_effect_option = we
        g.strat = tch
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    print("--- %s（%d 局）" % (tag, games))
    total = 0
    for k, s in stats.items():
        n = s['n']
        total += n
        per = n / games
        h = entropy(s['lbl'])
        top = sorted(s['lbl'].items(), key=lambda x: -x[1])[:2]
        top_s = str({kk: f"{100*v/n:.0f}%" for kk, v in top}) if n else '{}'
        print(f"  {k:<11} {n} 次 | {per:.2f}/局 | 熵 {h:.2f}bit | 分布top2 {top_s}")
    print(f"  总决策点 {total} = {total/games:.2f}/局")
    return stats


def main():
    games = int(os.environ.get('SURVEY_GAMES', '30'))
    print("===== M3 新环境预研 (3) 多策略老师采样（%d 局/组）=====" % games)
    # ① 确定性老师（V1 规则，对照）
    from engine.ai import RuleAI
    run_games(lambda rng: RuleAI(rng=rng), games, 'V1 确定性规则(对照)')
    # ② ε 扰动老师（出牌带噪声 → 非确定性）
    class RuleAIEpsLocal(RuleAI):
        def __init__(self, rng, eps=0.3):
            super().__init__(rng=rng)
            self.eps = eps
        def use_phase_action(self, game, p):
            import random as _r
            if _r.random() < self.eps:
                hs = list(p.hand)
                if hs:
                    import random
                    c = random.choice(hs)
                    try:
                        game.use_card(p, c, [t for t in game.alive_players() if t is not p][:1])
                        return True
                    except Exception:
                        pass
            return super().use_phase_action(game, p)
    # 注：RuleAIEps 已在 sg2_train 中，用其行为
    from src.train.sg2_train import RuleAIEps
    def mk_eps(rng):
        base_ = RuleAI(rng=rng)
        return RuleAIEps(base_, rng=rng, eps=0.3)
    run_games(mk_eps, games, 'V2 ε=0.3 扰动老师')
    # ③ 随机弃牌老师（弃牌阶段随机 → 手牌结构随机化）
    class RuleV3L(RuleAI):
        def choose_discard(self, game, p, num, area='h', prompt=''):
            cards = list(p.getPosCards(area))
            self.rng.shuffle(cards)
            return cards[:num]
    run_games(lambda rng: RuleV3L(rng=rng), games, 'V3 随机弃牌老师')
    print("对照：card_from 有效带标签点 0.18/局（此前分化点 x 频次）")
    print("判据：>=3/局 才值得投入换规模；仍 <1 → 根因在确定性老师，改信号来源")


if __name__ == '__main__':
    main()