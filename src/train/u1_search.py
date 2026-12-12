# -*- coding: utf-8 -*-
"""U1 策略上界搜索（2026-11-12，零训练纯评估，12槽+tgs0 内）。

复用项目 M3 反事实搜索思想（候选=决策点动作、等价折叠=同名牌去重）做
【策略上界搜索】：从 c 格（规则出牌+tgs0，14%）出发，在「主公主掌出牌
策略」空间做贪心局部搜索——策略参数化为每牌型的出牌优先级权重列表，
翻转权重改变出牌偏好，逐步提升主胜。不训练、同批 N=300 评估。

事前判据（冻结）：搜索上界 <=20% → 未检出接近门槛策略（扩面依据）；
>=29% → 「不可达」作废、RL 训练问题；20-29% 如实报不判方向。
禁止用 c 格 14% 直接充当搜索上界。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, N_ACTIONS, _lt

# 出牌优先级权重（牌型→权重），搜索空间 = 调整这些权重
TYPE_W = {'sha': 3, 'tao': 3, 'shan': 1, 'wuxie': 2, 'guohe': 3, 'shunshou': 3,
          'wuzhong': 4, 'juedou': 2, 'nanman': 2, 'wanjian': 2, 'equip': 2,
          'jiu': 1, 'other': 1}


class SearchPolicy(object):
    def __init__(self, weights):
        self.w = dict(weights)

    def use_phase_action(self, game, p, strat_og, rng=None):
        if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            cards = act_choices(p)
            if cards:
                # 按权重选最高优先牌（同权按手牌序）
                best = None
                for c in cards:
                    k = c.cardtype if getattr(c, 'cardtype', '') == 'equip' else c.name
                    w = self.w.get(k, 1)
                    if best is None or w > best[1]:
                        best = (c, w)
                if best:
                    pick = best[0]
                    tgs = _lt(game, p, pick)
                    if tgs:
                        try:
                            game.use_card(p, pick, [tgs[0]])
                            return True
                        except Exception:
                            pass
        return strat_og(game, p)


def eval_policy(weights, seedbase, N):
    wins = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        sp = SearchPolicy(weights)
        base.use_phase_action = lambda game, p, oo=og: sp.use_phase_action(game, p, oo)
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        wins += int(g.winner == 'zhu')
    return 100 * wins / N


def local_search(seedbase, N, iters=40, k_flip=1):
    """从 c 格权重出发（默认=规则偏好近似），贪心翻转权重。"""
    N_init = 80  # 快速初筛
    best_w = dict(TYPE_W)
    best_score = eval_policy(best_w, seedbase, N_init)
    print(f"[U1] 初始（c格近似权重）主胜 {best_score:.1f}% (N={N_init})", flush=True)
    keys = list(TYPE_W.keys())
    for it in range(iters):
        cands = []
        for k in keys:
            for delta in (+1, -1):
                w2 = dict(best_w)
                w2[k] = max(1, min(8, w2[k] + delta))
                s = eval_policy(w2, seedbase, N_init)
                cands.append((s, w2))
        cands.sort(key=lambda x: -x[0])
        s_best, w_best = cands[0]
        if s_best > best_score + 0.3:  # 提升>0.3pt 才接受
            best_score, best_w = s_best, w_best
        else:
            break
    # 终评估（同批 N）
    final = eval_policy(best_w, seedbase, N)
    return best_w, final


def main():
    N = 300
    sb = 20261127
    w, score = local_search(sb, N, iters=30)
    print(f"[U1] 搜索上界（12槽+tgs0，局部搜索）: 主胜 {score:.1f}% (N={N})", flush=True)
    print(f"[U1] 最优权重: {w}", flush=True)
    # vs ε 直接配对
    from z1z2 import paired
    r = paired(('search', 0.0), ('eps', 0.2), sb, N, agents={})
    # 需要 search 臂接入 run_arm——此处简化：search 用 eval_policy 主胜与 eps 29% 边际差
    # （配对需 search 臂进 run_arm，改 z1z2 支持 search 权重字典）
    print(f"[U1] vs ε(29.0%) 边际差: {score - 29.0:+.1f}pt (配对 CI 待 search 臂接入)", flush=True)
    # 判据
    if score <= 20:
        verdict = '搜索上界<=20%: 末检出接近门槛策略，扩面取得硬依据'
    elif score >= 29:
        verdict = '搜索上界>=29%: 不可达作废，问题回RL训练方法'
    else:
        verdict = f'20-29%区间 上界{score:.1f}%: 如实报不判方向'
    print(f"[U1] 判据: {verdict}", flush=True)


if __name__ == '__main__':
    main()