# -*- coding: utf-8 -*-
"""E3 判据前最后一次构成核对：真目标类牌 D 类（目标∉{tgs0,tgs1}）按牌型分列，
剔除「非目标类牌但 _lt 返回候选（语义噪音）」，得到干净一致率。"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import _lt

TARGET_CLASS = {'sha', 'juedou', 'nanman', 'wanjian', 'guohe', 'shunshou', 'lebu',
                'bingliang', 'tiesuo', 'huogong', 'shandian'}
NON_TARGET_AS_D = {}


def main():
    sb = 20261127
    c = {'tgs0': 0, 'tgs1': 0, 'D': 0, 'D_by': {}, 'samples': {}}
    for gi in range(300):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, hc in enumerate(hand[:11]):
                    if hc is card:
                        idx = ci
                        break
                if idx is None:
                    for ci, hc in enumerate(hand[:11]):
                        if hc.name == getattr(card, 'name', None):
                            idx = ci
                            break
                if idx is not None:
                    nm = getattr(card, 'name', '?')
                    tgs = _lt(g, p, card)
                    a0 = targets[0].name if (targets and len(targets) > 0) else None
                    tnames = [getattr(t, 'name', '?') for t in tgs]
                    if nm in TARGET_CLASS and tnames:
                        if a0 == tnames[0]:
                            c['tgs0'] += 1
                        elif len(tnames) >= 2 and a0 == tnames[1]:
                            c['tgs1'] += 1
                        elif a0 is not None and a0 not in tnames:
                            c['D'] += 1
                            c['D_by'][nm] = c['D_by'].get(nm, 0) + 1
                            if nm not in c['samples']:
                                c['samples'][nm] = (a0, tnames)
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    nAll = c['tgs0'] + c['tgs1'] + c['D']
    print(f"真目标类牌内: tgs[0]={c['tgs0']} tgs[1]={c['tgs1']} D(目标在外)={c['D']}",
          flush=True)
    print(f"D 类按牌型: {c['D_by']}", flush=True)
    print(f"D 类样例(牌型→(原生目标, tgs)): {c['samples']}", flush=True)
    print(f"一致率(∈{{tgs0,tgs1}}): {100*(c['tgs0']+c['tgs1'])/nAll:.1f}% (n={nAll})",
          flush=True)
    if c['D'] == 0 or (c['D'] > 0 and nAll and 100 * c['D'] / nAll < 2):
        print("→ 真目标类内 D 类≈0 → E3 基准问题（此前 49.8% 含非目标类 _lt 语义噪音），"
              "E3 候选撤回, 转 E2/E4 一次性核查", flush=True)
    elif c['D'] > 0:
        print(f"→ 真目标类 D 类 {c['D']} 次 ({100*c['D']/nAll:.1f}%) "
              f"→ 判 E3 目标编码待修（报占比/样例如上）", flush=True)


if __name__ == '__main__':
    main()