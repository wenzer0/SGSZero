# -*- coding: utf-8 -*-
"""M3 respond 新目标先验诊断（2026-11-10：该目标有无可学信号，零训练只读）。

respond 有效点（有牌可出、需实质决策）已普查：6.57 次/局、False57%/True43%、熵 0.98bit。

先验问题：标签是否随状态变化？
  - 若「出/不出」在不同状态下恒同比例（条件熵≈无条件熵、无可分性）→
    表面非常数、实际状态无关 → M1a 91.8% 常数的同型复发 → 目标无效
  - 若标签随状态显著变化（状态分组间分布差异大、可分性好）→ 有可学信号

测量（不训练）：
 1) 无条件熵 H(label)
 2) 按粗糙状态分组（手牌数 / 对方HP / 回合数 / 是否濒死）的条件熵 H(label|group)
    互信息 I = H(label) - H(label|group)（>0 且显著 = 标签部分由状态决定）
 3) 每决策点记录：发牌种子+响应需求（秒/闪/桃）+ 出/不出 + 上下文，跨局聚合
    看同一响应需求下标签分布是否稳定（可预测性）
"""
import os, random, sys, math, statistics
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def ent_p(p):
    h = 0.0
    for x in p:
        if x > 0:
            h -= x * math.log2(x)
    return h


def cond_ent(split_label):
    """split_label: list of label-lists per group → H(label|group) 加权。"""
    tot = sum(len(g) for g in split_label)
    h = 0.0
    for g in split_label:
        n = len(g)
        if n == 0:
            continue
        p1 = sum(g) / n
        h += (n / tot) * ent_p([p1, 1 - p1])
    return h


def main():
    games = int(os.environ.get('SURVEY_GAMES', '60'))
    rows = []   # (label, 手牌数, 对方总HP, 回合, 响应需求, 濒死?)
    for gi in range(games):
        rng = random.Random(84000 + gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.respond

        def crs(game, p, card_spec, prompt='', evt='respond'):
            # 有牌可出判断：手牌含需求牌
            spec = card_spec if isinstance(card_spec, str) else str(card_spec)
            has = any(c.name == spec for c in p.hand) or any(spec in c.name for c in p.hand)
            if not has and evt == 'respond':
                # 兜底：手非空即算有效（规则 respond 被调通常有可出选择）
                has = len(p.hand) > 0
            opp_hp = sum(q.hp for q in game.alive_players() if q is not p)
            dying = 1 if (hasattr(game, 'dying') and getattr(game, 'dying', None) is p) else 0
            r = og(game, p, card_spec, prompt, evt)
            if has:
                rows.append((1 if r else 0, len(p.hand), opp_hp,
                             getattr(game, 'roundNumber', 0) + 1, spec, dying))
            return r
        base.respond = crs
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass

    n = len(rows)
    print(f"===== M3 respond 新目标先验（{games} 局，{n} 有效决策点） =====")
    if n < 50:
        print("样本过少，重跑更多局")
        return
    labels = [r[0] for r in rows]
    p1 = sum(labels) / n
    H_uncond = ent_p([p1, 1 - p1])
    print(f"无条件熵 H(label) = {H_uncond:.3f}bit (p1={100*p1:.0f}%)")

    # 按响应需求分组（秒/闪/桃/...）条件熵
    by_spec = {}
    for r in rows:
        by_spec.setdefault(r[4], []).append(r[0])
    H_c_spec = cond_ent(list(by_spec.values()))
    I_spec = H_uncond - H_c_spec
    print(f"按需求分组: {len(by_spec)} 类 | H(label|spec)={H_c_spec:.3f} | MI={I_spec:.3f}bit")

    # 按对方总HP高低分组
    hp_med = statistics.median(r[2] for r in rows)
    by_hp = []
    for r in rows:
        by_hp.append((r[0], 0 if r[2] >= hp_med else 1))
    grp_hp = {0: [], 1: []}
    for lab, hpk in by_hp:
        grp_hp[hpk].append(lab)
    H_c_hp = cond_ent([grp_hp[0], grp_hp[1]])
    I_hp = H_uncond - H_c_hp
    print(f"按对方HP高/低分组 | H(label|hp)={H_c_hp:.3f} | MI={I_hp:.3f}bit")

    # 按手牌数分组
    by_hc = {}
    for r in rows:
        k = min(r[1], 8)   # 截到8
        by_hc.setdefault(k, []).append(r[0])
    H_c_hc = cond_ent(list(by_hc.values()))
    I_hc = H_uncond - H_c_hc
    print(f"按手牌数分组: {len(by_hc)} 档 | H(label|hc)={H_c_hc:.3f} | MI={I_hc:.3f}bit")

    # 综合判据：任何分组 MI >= 0.05bit → 标签部分由状态决定（有可学信号）
    max_im = max(I_spec, I_hp, I_hc)
    print(f"最大互信息 = {max_im:.3f}bit")
    if max_im >= 0.05:
        print("→ 标签随状态变化（可学信号的初步证据）—— 监督头起步可行")
    elif max_im >= 0.02:
        print("→ 弱状态关联（边缘）—— 需更细分组/更大样本确认")
    else:
        print("→ 标签与这些状态维度几乎无关（表面非常数实际状态无关风险）—— 需其他状态维度或判目标无效")
    print(f"（mi 以 {games} 局估计，CI 未含；这属先验筛选，最终由监督头训练验证）")


if __name__ == '__main__':
    main()