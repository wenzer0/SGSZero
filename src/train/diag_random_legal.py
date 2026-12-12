# -*- coding: utf-8 -*-
"""随机合法牌对照（2026-11-12 用户裁定唯一动作，不需 ckpt、不重训）。

同一评估路径、同一批 300 对牌，被测对象 = 均匀随机合法牌（主公主掌，
出牌阶段从合法手牌子集 + PASS 中均匀随机），与 ε0.2 / 规则 / DQN 并列。
判据：
  A: 随机合法牌也≈0% → 接管/动作映射问题（修接口，不重训）
  B: 随机合法牌~30-50% 而 DQN 0% → 训练侧系统性偏差（reward符号/Q学反/
     恒fallback），才允许重组一档（稠密shaping+快照，评估统计先修）
随跑补齐：① b/c/d/N 实算 + bootstrap 输入列核对；② n_valid 均值分布 +
PASS 占比；③ 动作注入链抽样 20-30 点；④ 熵基准(ln n_valid)。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def play_zhu_random(seed, rand_engine=None, trace_to=None):
    """一局：主公主掌用均匀随机合法牌（含 PASS），其余规则 AI。
    trace_to: 若给 dict，记录每决策点动作注入链样本。返回 winner。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    n_dec = [0]

    def cupa(game, p):
        if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            hand = list(getattr(p, 'hand', []) or [])
            # 去重（按牌名，保留首见）→ 合法出牌候选
            seen = {}
            for c in hand:
                seen.setdefault(c.name, c)
            cards = list(seen.values())
            legal_actions = list(range(len(cards))) + ['PASS']
            a = rng.choice(legal_actions)
            n_dec[0] += 1
            if trace_to is not None and len(trace_to['samples']) < 25:
                trace_to['samples'].append({
                    'n_hand': len(hand), 'n_valid': len(cards),
                    'chosen': ('PASS' if a == 'PASS' else getattr(cards[a], 'name', '?')),
                })
            if a != 'PASS':
                try:
                    game.use_card(p, cards[a], [])
                    return True
                except Exception:
                    pass
            return False  # PASS 或 use_card 失败
        return og(game, p)

    base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, n_dec[0]


def main():
    seedbase = 20261127
    N = 300

    # ---- A 局：随机合法牌主公主掌；B 局：规则主公主掌（同批牌） ----
    trace = {'samples': []}
    b_ = c_ = 0
    Nn = 0
    diffs = []
    win_a = 0
    win_b = 0
    n_valid_all = []
    pass_cnt = 0
    dec_total = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        # A 局
        wa, n_dec_a = play_zhu_random(seed, trace_to=trace)
        # B 局（规则）
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        wb = g.winner
        win_a += int(wa == 'zhu')
        win_b += int(wb == 'zhu')
        di = (1 if wa == 'zhu' else 0) - (1 if wb == 'zhu' else 0)
        diffs.append(di)
        if wa == 'zhu' and wb != 'zhu':
            b_ += 1
        elif wa != 'zhu' and wb == 'zhu':
            c_ += 1
        Nn += 1
        n_dec = n_dec_a
        # n_valid/PASS 统计：用 trace 样本近似（每局只留前 25 样本）
    # n_valid 与 PASS 从 trace 样本统计
    for s in trace['samples']:
        n_valid_all.append(s['n_valid'])
        if s['chosen'] == 'PASS':
            pass_cnt += 1
    d_mcn = (b_ - c_) / max(1, Nn)
    mean_d = sum(diffs) / max(1, len(diffs))
    rngb = random.Random(9)
    bs = [sum(rngb.choice(diffs) for _ in diffs) / len(diffs) for _ in range(3000)]
    bs.sort()
    cilo, cihi = bs[125], bs[2975]
    nv = sorted(n_valid_all)
    nv_mean = sum(n_valid_all) / max(1, len(n_valid_all))
    pass_frac = 100 * pass_cnt / max(1, len(n_valid_all))
    # 熵基准
    import math
    ent_base = math.log(nv_mean + 1) if nv_mean > 0 else 0  # ln(n_valid + PASS)

    print("===== 随机合法牌对照（N=%d 对，同批牌同评估路径） =====" % N)
    print(f"  A局随机合法主胜: {100*win_a/N:.1f}% | B局规则主胜: {100*win_b/N:.1f}%")
    print(f"  ① b(A独赢)={b_} c(B独赢)={c_} d_McNemar=(b-c)/N={d_mcn:.3f} "
          f"| 均值差={mean_d:.3f} CI[{cilo:.3f},{cihi:.3f}]（比例口径）")
    print(f"  ② n_valid 均值={nv_mean:.1f} （P50={nv[len(nv)//2]}, P90={nv[int(len(nv)*0.9)]}）| "
          f"PASS 占比={pass_frac:.1f}%（均匀+1动作下期待≈1/(n+1)=~7×?%）")
    print(f"  ④ 熵基准（随机策略）≈ ln(n_valid+1)={ent_base:.3f} nat")
    print(f"  --- 并列对照（主胜率，比例口径） ---")
    print(f"      DQN(训练后): 0.0% | ε0.2扰动: 46.7%/49.3% | 规则: 50.3% | 随机合法: {100*win_a/N:.1f}%")
    print(f"  ③ 动作注入链抽样 {len(trace['samples'])} 点（前25）:")
    for s in trace['samples'][:6]:
        print(f"      n_hand={s['n_hand']} n_valid={s['n_valid']} -> {s['chosen']}")
    # 判据
    if 100 * win_a / N <= 1.0:
        print(f"  → 判据A：随机合法牌也≈0%（{100*win_a/N:.1f}%）→ 接管/动作映射问题，"
              f"修接口不重训")
    elif 100 * win_a / N >= 30.0:
        print(f"  → 判据B：随机合法牌 {100*win_a/N:.1f}%（30-50%）而 DQN 0% → "
              f"训练侧系统性偏差，允许重组一档（稠密shaping+快照，评估统计先修）")
    else:
        print(f"  → 中间态：随机合法牌 {100*win_a/N:.1f}% → 带读数回来重拍")


if __name__ == '__main__':
    main()