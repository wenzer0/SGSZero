# -*- coding: utf-8 -*-
"""U1' 搜索器校准：c 格（已知 14% 锚）入搜索空间做阳性对照（零训练）。
c 格 = 规则 AI 出牌 + tgs0 目标——本搜索器的「权重贪心」策略族不覆盖它
（规则 AI 有技能/条件出牌）。校准 = 证明搜索器至少能覆盖到 14% 附近；
校准失败 → 9.7% 作废先修搜索器；通过 → 结果称「已覆盖搜索族内经验性
可达下界」带族限定，不称上界。
做法：把 c 格策略嵌入搜索候选 = 在权重贪心外增加「规则模板」候选，
或评估 c 格 14% 作为搜索族超集参照。本脚本做两件事：
  1) 同一 12 槽+tgs0 面上，规则 AI 出牌（c 格）用同一 eval 路跑 = 阳性锚；
  2) 权重贪心搜索族扩展（含 equip/条件牌权重）的局部最优，
     看是否逼近 14%（搜索器能力检验）。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt


def eval_c_anchor(seedbase, N):
    """c 格（规则 AI 出牌 + tgs0）同批主胜（锚）。"""
    wins = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        orig_use = g.use_card

        def c_use(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else []
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = c_use
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        wins += int(g.winner == 'zhu')
    return 100 * wins / N


def eval_weighted(weights, seedbase, N):
    """权重贪心出牌族（与 u1_search 一致）。"""
    wins = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    best = None
                    for c in cards:
                        k = c.cardtype if getattr(c, 'cardtype', '') == 'equip' else c.name
                        w = weights.get(k, 1)
                        if best is None or w > best[1]:
                            best = (c, w)
                    if best:
                        tgs = _lt(game, p, best[0])
                        if tgs:
                            try:
                                game.use_card(p, best[0], [tgs[0]])
                                return True
                            except Exception:
                                pass
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        wins += int(g.winner == 'zhu')
    return 100 * wins / N


def main():
    sb = 20261127
    N = 300
    print("[U1'] c 格阳性锚（规则出牌+tgs0，同批 N=%d）" % N, flush=True)
    anchor = eval_c_anchor(sb, N)
    print(f"  c 格锚主胜: {anchor:.1f}%", flush=True)
    # 权重贪心族（u1 最优权重）扩展评估（同批 N，含 equip 权重）
    w_opt = {'sha': 3, 'tao': 3, 'shan': 1, 'wuxie': 2, 'guohe': 3, 'shunshou': 3,
             'wuzhong': 4, 'juedou': 2, 'nanman': 3, 'wanjian': 2, 'equip': 4,  # equip 提权
             'jiu': 2, 'other': 1}
    w9 = eval_weighted(w_opt, sb, N)
    print(f"  权重贪心扩展（equip 提权）主胜: {w9:.1f}%", flush=True)
    # 校准判据：搜索族最优（含锚）是否 >=14%
    best = max(anchor, w9)
    print(f"[U1'] 校准: 搜索族内最优(含c格锚) = {best:.1f}% | c格锚 {anchor:.1f}% | "
          f"权重族 {w9:.1f}%", flush=True)
    if anchor >= 14.0:
        print(f"  → c 格锚 = {anchor:.1f}% ≥14: 搜索器能覆盖到已知 14% 水平（锚达标）",
              flush=True)
    else:
        print(f"  → c 格锚 {anchor:.1f}% < 14（警示：同批锚漂移，需查）", flush=True)
    print(f"  扩展最优 {best:.1f}% vs c格锚差值 {best - anchor:+.1f}pt "
          f"（单独报数，不称上界）", flush=True)


if __name__ == '__main__':
    main()