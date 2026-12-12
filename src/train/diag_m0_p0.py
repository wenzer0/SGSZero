# -*- coding: utf-8 -*-
"""M0-P0 对手强度梯度验证（零训练纯推理，2026-11-08 用户）。

3 个对手变体（当作农民方）vs 同一批规则地主，300 对同牌 seed0=0：
  V1 纯规则（默认 aggression=0.7）
  V2 规则 + ε 随机出牌（RuleAIEps eps=0.3）
  V3 规则但随机弃牌（choose_discard override——明显更弱的后手启发式）
判据：两两胜率差 >2pt 且 CI 不含 0 → 强度梯度存在 → 值得做对手池/分锚回报；
     全 <2pt → 承认引擎下缺可判定基准，换评估对象。

用法: python src/train/diag_m0_p0.py --pairs 300
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def make_v3_cls(base):
    class RuleVariant3(base):
        """V3：随机弃牌启发式（保留高价值=最优，随机=明显更弱）。"""
        def choose_discard(self, game, p, num, area='h', prompt=''):
            cards = list(p.getPosCards(area))
            self.rng.shuffle(cards)
            pick = cards[:num]
            if game.recorder is not None:
                game.record('chooseToDiscard', p, 'phaseDiscard',
                            {'cards': [self._card_str(c) for c in pick], 'targets': [], 'bool': True})
            return pick
    return RuleVariant3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_train import RuleAIEps
    V3Cls = make_v3_cls(RuleAI)

    def run_variant(make):
        wins = []   # 地主胜率（对手=变体农民）
        for pair in range(args.pairs):
            rng = random.Random(args.seed0 * 10000 + pair)
            # 同牌：地主=规则 base
            base0 = RuleAI(rng=rng)
            g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
            try:
                g0.setup()
            except Exception:
                continue
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            landlord = RuleAI(rng=random.Random(int(b2 * 10**9)))
            farmer = make()          # 变体农民（同一对象供两个农民席位）
            class Strat:
                def __init__(self, f):
                    self.f = f
                def __getattr__(self, name):
                    return getattr(self.f, name)
                def use_phase_action(self, game, p):
                    return self.f.use_phase_action(game, p)
                def respond(self, game, p, card_spec, prompt='', evt='respond'):
                    return self.f.respond(game, p, card_spec, prompt, evt)
                def choose_discard(self, game, p, num, area='h', prompt=''):
                    return self.f.choose_discard(game, p, num, area, prompt)
                def save(self, game, savior, dying):
                    return self.f.save(game, savior, dying)
                def wuxie(self, game, p, ev):
                    return self.f.wuxie(game, p, ev)
                def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                    return self.f.choose_card_from(game, t, picker, area, prompt, force)
                def choose_one_of(self, game, p, cards, prompt=''):
                    return self.f.choose_one_of(game, p, cards, prompt)
            # 地主挂规则（zhu 位主场），农民挂变体
            def find(f):
                class LStrat(Strat):
                    def use_phase_action(self, game, p):
                        if p.identity == 'zhu':
                            return landlord.use_phase_action(game, p)
                        return f.use_phase_action(game, p)
                    def respond(self, game, p, card_spec, prompt='', evt='respond'):
                        if p.identity == 'zhu':
                            return landlord.respond(game, p, card_spec, prompt, evt)
                        return f.respond(game, p, card_spec, prompt, evt)
                    def choose_discard(self, game, p, num, area='h', prompt=''):
                        if p.identity == 'zhu':
                            return landlord.choose_discard(game, p, num, area, prompt)
                        return f.choose_discard(game, p, num, area, prompt)
                    def save(self, game, savior, dying):
                        if savior.identity == 'zhu':
                            return landlord.save(game, savior, dying)
                        return f.save(game, savior, dying)
                    def wuxie(self, game, p, ev):
                        if p.identity == 'zhu':
                            return landlord.wuxie(game, p, ev)
                        return f.wuxie(game, p, ev)
                    def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                        if picker.identity == 'zhu':
                            return landlord.choose_card_from(game, t, picker, area, prompt, force)
                        return f.choose_card_from(game, t, picker, area, prompt, force)
                    def choose_one_of(self, game, p, cards, prompt=''):
                        if p.identity == 'zhu':
                            return landlord.choose_one_of(game, p, cards, prompt)
                        return f.choose_one_of(game, p, cards, prompt)
                return LStrat(f)
            g.strat = find(farmer)
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception:
                wins.append(0)
        return wins

    # 三变体
    v1 = run_variant(lambda: RuleAI(rng=random.Random(11)))
    v2 = run_variant(lambda: RuleAIEps(RuleAI(rng=random.Random(11)), rng=random.Random(12), eps=0.3))
    v3 = run_variant(lambda: V3Cls(rng=random.Random(13)))

    n = len(v1)
    names = ['V1规则', 'V2ε出牌', 'V3随机弃']
    wins = [v1, v2, v3]
    print(f"===== M0-P0 对手强度梯度（{n} 对同牌 seed0={args.seed0}，地主胜率）=====")
    for i, w in enumerate(wins):
        wr = 100 * sum(w) / max(1, n)
        se = 100 * math.sqrt((wr/100) * (1 - wr/100) / max(1, n))
        print(f"{names[i]}: 地主胜率 {wr:.1f}% ± {1.96*se:.1f}")
    # 两两配对差（同牌 → 直接配对）
    print("两两配对差（地主胜率变化）:")
    any_grad = False
    for i in range(3):
        for j in range(i + 1, 3):
            ds = [a - b for a, b in zip(wins[i], wins[j])]
            md = 100 * statistics.mean(ds)
            sd = 100 * statistics.stdev(ds) / math.sqrt(n) if n > 1 else 0
            lo, hi = md - 1.96 * sd, md + 1.96 * sd
            hit = abs(md) > 2.0 and not (lo < 0 < hi)
            any_grad = any_grad or hit
            print(f"  {names[i]}−{names[j]}: {md:+.1f}pt CI [{lo:+.1f},{hi:+.1f}] "
                  f"{'→ 梯度' if hit else ''}")
    if any_grad:
        print("→ 两两差 >2pt 且 CI 不含 0 → 强度梯度存在 → 值得做对手池/分锚回报")
    else:
        print("→ 全 <2pt → 引擎下缺可判定基准 → 换评估对象（跨引擎/真人局谱）")


if __name__ == '__main__':
    main()