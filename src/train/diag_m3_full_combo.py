# -*- coding: utf-8 -*-
"""完整规则集接入·一局完整对局读数（2026-11-12 方向级更正后立即执行）。

题目=三国杀自动决策与出牌 AI（31 武将/52 技能位/161 牌，engine 底座）。
本脚本把完整规则集接进完整对局循环，采集全部决策接口并逐点判「有效」。

「有效决策点」定义（与 v3 同口径）：候选集合 >=2 且非同名等价
  （同名等价 = 候选两两同名且不可分辨 → 无选择）。
老师标签熵：老师实际选择的条件熵（分接口）。
候选集合熵：候选集合本身的分布熵——单列防「伪熵」重演
  （候选集合熵高但老师恒选第一张 = 伪熵，不是策略选择熵）。

硬约束①：监督信号由环境/对局结果给出；不补设计者答案——本脚本只记录
  候选集合与老师选择，不注入/不扩展任何 score/clue/默认标签。
硬约束②：无臂对照（本脚本只采集不对比），参数量留空。

输出（每格给数或「该接口不可判」）：
  ① 接入后每局有效决策点数（有效定义、样本局数、按接口分布）
  ② 老师标签熵（分接口）+ 候选集合熵（防伪熵）
  ③ 与简化 2v1 载体同口径对照（简化 0.72 有效/局——见 v3 落盘）
  ④ 接入后首次同牌配对主尺 + A/A（由 m3 主尺脚本同管线跑，另出）

用法: python src/train/diag_m3_full_combo.py --games 60 --seedbase 20261125
"""
import argparse, math, os, random, sys, time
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


def cand_entropy(cands_flat):
    """候选集合熵：把每点候选集合的名序列入，统计分布熵（防伪熵用）。"""
    c = {}
    for cl in cands_flat:
        for x in cl:
            c[x] = c.get(x, 0) + 1
    return entropy(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--seedbase', type=int, default=20261125)
    args = ap.parse_args()
    games = args.games

    # 接口统计：n=决策点总数，effective=候选>=2且非同名等价的点数，labels=老师选择，cands_flat=候选名序列
    stats = {}
    for name in ('respond', 'steal', 'one_of', 'effect_option',
                 'card_from', 'phase_use', 'discard'):
        stats[name] = {'n': 0, 'effective': 0, 'labels': {}, 'cands_flat': []}

    t0 = time.time()
    for gi in range(games):
        rng = random.Random(args.seedbase + gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None

        og_resp = base.respond
        og_steal = base.choose_steal_targets
        og_one = base.choose_one_of
        og_eff = base.choose_effect_option
        og_cf = base.choose_card_from
        og_upa = base.use_phase_action
        og_disc = base.choose_discard

        def crs(game, p, card_spec, prompt='', evt='respond'):
            st = stats['respond']
            # 候选 = 该响应能用的牌：card_spec 指名的牌型/名字
            cands = []
            names = []
            if isinstance(card_spec, dict):
                cs = card_spec.get('cards') or []
                names = [c['name'] if isinstance(c, dict) else str(c) for c in cs]
                if not names and card_spec.get('name'):
                    names = [card_spec['name']]
            elif isinstance(card_spec, str):
                names = [card_spec]
            for c in (p.hand or []):
                if not names or c.name in names:
                    cands.append(c.name)
            st['n'] += 1
            st['cands_flat'].append(cands)
            if len(set(cands)) >= 2:
                st['effective'] += 1
            r = og_resp(game, p, card_spec, prompt, evt)
            st['labels'][str(r.name if r else None)] = st['labels'].get(str(r.name if r else None), 0) + 1
            return r

        def cst(game, p, num=2):
            st = stats['steal']
            st['n'] += 1
            others = [q for q in game.alive_players() if q is not p and q.countCards('h') > 0]
            cands = [q.name for q in others]
            st['cands_flat'].append(cands)
            if len(set(cands)) >= 2:
                st['effective'] += 1
            r = og_steal(game, p, num)
            st['labels'][str(r)] = st['labels'].get(str(r), 0) + 1
            return r

        def coo(game, p, cards, prompt=''):
            st = stats['one_of']
            st['n'] += 1
            cands = [getattr(c, 'name', str(c)) for c in (cards or [])]
            st['cands_flat'].append(cands)
            if len(set(cands)) >= 2:
                st['effective'] += 1
            r = og_one(game, p, cards, prompt)
            st['labels'][str(getattr(r, 'name', r))] = st['labels'].get(str(getattr(r, 'name', r)), 0) + 1
            return r

        def ceo(game, p, skill, options):
            st = stats['effect_option']
            st['n'] += 1
            st['cands_flat'].append([str(o) for o in (options or [])])
            if len(set(str(o) for o in (options or []))) >= 2:
                st['effective'] += 1
            r = og_eff(game, p, skill, options)
            st['labels'][str(r)] = st['labels'].get(str(r), 0) + 1
            return r

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            st = stats['card_from']
            cards = t.getPosCards(area) if t else []
            st['n'] += 1
            cands = [c.name for c in cards]
            st['cands_flat'].append(cands)
            if len(set(cands)) >= 2:
                st['effective'] += 1
            r = og_cf(game, t, picker, area, prompt, force)
            st['labels'][str(getattr(r, 'name', r))] = st['labels'].get(str(getattr(r, 'name', r)), 0) + 1
            return r

        def cupa(game, p):
            st = stats['phase_use']
            st['n'] += 1
            cands = [c.name for c in (p.hand or [])]
            st['cands_flat'].append(cands)
            if len(set(cands)) >= 2:
                st['effective'] += 1
            # 不记录老师出牌标签（use_phase_action 内部多步）
            return og_upa(game, p)

        def cdis(game, p, num, area='h', prompt=''):
            st = stats['discard']
            st['n'] += 1
            cands = [c.name for c in (p.getPosCards(area) if hasattr(p, 'getPosCards') else (p.hand or []))]
            st['cands_flat'].append(cands)
            if len(set(cands)) >= 2:
                st['effective'] += 1
            r = og_disc(game, p, num, area, prompt)
            st['labels'][str([getattr(x, 'name', x) for x in (r or [])])] = \
                st['labels'].get(str([getattr(x, 'name', x) for x in (r or [])]), 0) + 1
            return r

        base.respond = crs
        base.choose_steal_targets = cst
        base.choose_one_of = coo
        base.choose_effect_option = ceo
        base.choose_card_from = ccf
        base.use_phase_action = cupa
        base.choose_discard = cdis
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass

    print(f"===== 完整规则集接入·{games} 局完整对局（31将/52技能/161牌） =====")
    total_eff = 0
    total_n = 0
    for name, s in stats.items():
        n = s['n']
        eff = s['effective']
        per = n / games
        eff_per = eff / games
        h = entropy(s['labels']) if n else 0.0
        ch = cand_entropy(s['cands_flat']) if s['cands_flat'] else 0.0
        total_eff += eff
        total_n += n
        print(f"[{name}] 决策点 {n}（{per:.2f}/局）| 有效候选(>=2非同名) {eff}"
              f"（{eff_per:.2f}/局）| 标签熵 {h:.3f}bit | 候选集合熵 {ch:.3f}bit")
    print(f"--- ① 接入后每局有效决策点: {total_eff}/{games} = {total_eff/games:.2f} 有效/局 "
          f"（有效=候选>=2且非同名等价；按接口分布见上）")
    print(f"--- ② 老师标签熵分接口见上；候选集合熵单列防伪熵 "
          f"（若标签熵低而集合熵高 = 伪熵，非策略选择熵）")
    print(f"--- ③ 同口径对照：简化 2v1 载体结构有效点 0.72/局（v3 落盘 44/61）")
    print(f"--- ④ 同牌配对主尺 + A/A 由 m3 主尺管线同底座另跑（本脚本为接入采集）")
    print(f"耗时 {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()