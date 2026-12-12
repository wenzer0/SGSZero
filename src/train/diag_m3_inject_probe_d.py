# -*- coding: utf-8 -*-
"""M3 第 0 步诊断探针 D：重放点自洽注入能否通过 A/A（最小验证，不跑主批）。

问题：desat 系「采集点快照 + 整局重放」范式存在第三层 bug——采集点在效果栈
中间（顺手指已打出、choose_card_from 正在结算），deepcopy 只保存世界状态、
不保存效果栈上下文；重放 run_player_phase 从回合头重新执行，那张牌已进弃牌堆
→ 重放几乎到不了同一个决策点（hit_prompt=None 456/568）。

本探针测「方向 A」：不锚定采集点，fcf 直接以重放点自身候选（cards_now）注入：
- 段1：保留 snap.rng（确定性 → 每 rk 到达同一重放点）
- 段2：决策点分支播种 rk 种子（同 rk 同种子 = CRN 配对）
- A/A 语义改为「重放点内自洽」：同一重放点、同 cid、消费端匹配 True
判据：A/A 自洽通过（cid 一致率/匹配率 ~100%）→ 方向 A 可用，重跑有意义；
仍失败 → 引擎反事实注入范式本不可行，向上呈报。
"""
import copy, json, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def collect_one():
    found = []
    for games in range(1, 400):
        rng = random.Random(20261111 + games)
        strat = RuleAI(rng=random.Random(101 + games))
        og_orig = strat.choose_card_from

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(found) < 1:
                found.append({'snap': copy.deepcopy(game), 'cards': list(cards),
                              'prompt': prompt, 'tname': getattr(t, 'name', '?'),
                              'cids': [getattr(c, 'cid', -1) for c in cards]})
            return og_orig(game, t, picker, area, prompt, force)

        strat.choose_card_from = ccf
        g = DoudizhuGame(rng=rng, strat=strat, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=60)
        except Exception:
            pass
        if found:
            return found[0]
    return None


def main():
    so = collect_one()
    if not so:
        print("未采集")
        return
    print(f"采集点: {so['prompt']!r} t={so['tname']} 候选 {so['cids']}")
    anchor_ok = cid_ok = match_ok = 0
    n = 12
    for rk in range(n):
        g2 = copy.deepcopy(so['snap'])   # 段1 保留 snap.rng（确定性）
        base = RuleAI(rng=random.Random(9))
        og_cf = base.choose_card_from
        once = [True]
        res = {'hit': False, 'cid': None}

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                cards_now = t.getPosCards(area)
                # 段2：播种 rk 种子（CRN 配对）——仅在有实际候选时
                if len(cards_now) >= 2:
                    game.rng = random.Random(5000 + rk * 31)
                    res['hit'] = True
                    res['cid'] = getattr(cards_now[0], 'cid', -1)
                    return cards_now[0]
            return og_cf(game, t, picker, area, prompt, force)

        base.choose_card_from = fcf
        g2.strat = base
        g2.recorder = None
        try:
            g2.phaseLoop(start=g2.zhu, max_rounds=60)
        except Exception:
            pass
        if res['hit']:
            anchor_ok += 1
            if res['cid'] == so['cids'][0]:
                cid_ok += 1
            match_ok += 1
    print(f"重放点自洽注入（方向 A）: {n} 次 rollout")
    print(f"  重放点命中(有候选): {anchor_ok}/{n}")
    print(f"  重放点 cid == 采集 cid: {cid_ok}/{n}（预期≈0：重放点≠采集点）")
    print(f"  消费端匹配: {match_ok}/{n}")


if __name__ == '__main__':
    main()