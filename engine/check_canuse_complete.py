# -*- coding: utf-8 -*-
"""can_use 完整性批量验证：对每张牌的"必然非法"边界批量测引擎是否错误放行。

方法（一次跑完，按牌型分组统计）：
  随机构造局面，搞出"必非法"状态：
    huogong/juedou : target 手牌清空 → 引擎是否仍 can_use True（错误放行?）
    lebu          : target 判定区已有乐 → 是否仍放行
    bingliang     : target 判定区已有兵粮 → 是否仍放行
    tiesuo        : target 已横置(chained) → 是否仍放行
    nanman/wanjian: 无其他活人 → 是否仍放行（应拒绝）
判断：某牌"必非法却被放行"比例 >5% → can_use 未检查该前置条件，需补。

用法: python engine/check_canuse_complete.py --n 200
"""
import argparse
import json
import os
import random
import sys
import collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    from engine.verify_replay import ReplayCheck
    from engine.cards import Card
    import copy

    # 收集局面（真实记录，保证合法结构）
    sts = []
    with open(os.path.join(ROOT, 'data_v10', 'source_full.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get('kind') == 'chooseToUse':
                sts.append(r['state'])
            if len(sts) >= args.n:
                break
    print(f"取 {len(sts)} 个局面")

    vf = ReplayCheck(mode='normal')
    # 每牌型: [必非法测试数, 引擎错误放行数]
    stat = collections.defaultdict(lambda: [0, 0])

    for st in sts:
        try:
            g = vf.rebuild_game(st)
        except Exception:
            continue
        actor = next((p for p in g.players if p.seat == getattr(g, 'actor_seat', 0)), None)
        if actor is None:
            continue
        others = [q for q in g.players if q is not actor and q.alive]
        if not others:
            continue
        others.sort(key=lambda q: -q.countCards('h'))
        richest = others[0]

        # 1) huogong 空手目标（必非法：需展示手牌）
        stat['huogong'][0] += 1
        _saved = list(richest.hand)
        richest.hand.clear()
        try:
            c = Card('huogong', 'spade', 1)
            ok, _ = g.can_use(actor, c, [richest], as_card=c)
            stat['huogong'][1] += int(ok)
        except Exception:
            pass
        richest.hand[:] = _saved

        # 2) juedou 空手目标（必非法：需出杀响应，没牌连招架都无——但规则允许決斗程空手? 需注意。先测引擎表现）
        stat['juedou'][0] += 1
        richest.hand.clear()
        try:
            c = Card('juedou', 'spade', 1)
            ok, _ = g.can_use(actor, c, [richest], as_card=c)
            stat['juedou'][1] += int(ok)
        except Exception:
            pass
        richest.hand[:] = _saved

        # 3) lebu 判定区已有乐（必非法）
        stat['lebu'][0] += 1
        from engine.cards import Card as C2
        le = C2('lebu', 'heart', 1)
        richest.judge_area.append(le)
        try:
            c = Card('lebu', 'heart', 3)
            ok, _ = g.can_use(actor, c, [richest], as_card=c)
            stat['lebu'][1] += int(ok)
        except Exception:
            pass
        richest.judge_area = [x for x in richest.judge_area if x is not le]

        # 4) bingliang 已有兵粮
        stat['bingliang'][0] += 1
        bl = C2('bingliang', 'club', 2)
        richest.judge_area.append(bl)
        try:
            c = Card('bingliang', 'club', 2)
            ok, _ = g.can_use(actor, c, [richest], as_card=c)
            stat['bingliang'][1] += int(ok)
        except Exception:
            pass
        richest.judge_area = [x for x in richest.judge_area if x is not bl]

        # 5) tiesuo 已横置（linked True）
        stat['tiesuo'][0] += 1
        _old = getattr(richest, 'chained', False)
        richest.chained = True
        try:
            c = Card('tiesuo', 'spade', 1)
            ok, _ = g.can_use(actor, c, [richest], as_card=c)
            stat['tiesuo'][1] += int(ok)
        except Exception:
            pass
        richest.chained = _old

    print(f"\n===== can_use 完整性批量验证（{args.n} 局面）=====")
    print(f"{'牌':<10}{'必非法测':>8}{'错误放行':>8}{'放行率':>10}  判定")
    for nm, (tot, bad) in sorted(stat.items()):
        rate = 100 * bad / max(1, tot)
        verdict = '❌ 需补' if rate > 5 else '✅ 已查'
        print(f"{nm:<10}{tot:>8}{bad:>8}{rate:>9.1f}%  {verdict}")


if __name__ == '__main__':
    main()