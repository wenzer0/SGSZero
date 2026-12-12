# -*- coding: utf-8 -*-
"""P44 复核（只读）：tao 臂 +6.0/+4.2pt 的机制
假设：451 维编码不含 hp（P39 已核实：32 牌型 one-hot + 8 先验类别 + 1 存在，×11），
      BC451 看不见「自己是否已受伤」→ 在满血时也吃桃（浪费）；
      prior_decide 的 tao 分支是 `if p.hp < p.maxHp` → 只在受伤时吃桃。
本脚本统计：BC 选 tao 的决策点里 hp 状态分布、prior 同期选择、二者分歧构成。
"""
import sys, os, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from collections import Counter
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

OUT = []


def log(s):
    print(s, flush=True)
    OUT.append(s)


def run(seedbase, bc, ngames=60):
    act_bc = Counter(); act_pr = Counter()
    tao_full = 0; tao_hurt = 0; tao_total = 0
    tao_prior_same = 0; tao_prior_other = 0; tao_prior_skip = 0
    other_pr = Counter()
    ndec = 0
    hp_dist = Counter()
    for gi in range(ngames):
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        def u_phase(game, p):
            nonlocal ndec, tao_full, tao_hurt, tao_total
            nonlocal tao_prior_same, tao_prior_other, tao_prior_skip
            if p.identity != 'zhu' or len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            n = len(cards)
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            m0 = torch.full((12,), -1e9)
            for k in range(n):
                m0[k] = 0.0
            m0[11] = 0.0
            a = int(torch.argmax(q[:12] + m0).item())
            pr = prior_decide(game, p)
            ndec += 1
            nm_bc = cards[a].name if a < n else 'skip'
            nm_pr = ('skip' if (pr is None or pr[0] >= n) else cards[pr[0]].name)
            act_bc[nm_bc] += 1
            act_pr[nm_pr] += 1
            if nm_bc == 'tao':
                tao_total += 1
                hurt = p.hp < p.maxHp
                hp_dist[(p.hp, p.maxHp)] += 1
                if hurt:
                    tao_hurt += 1
                else:
                    tao_full += 1
                if nm_pr == 'tao':
                    tao_prior_same += 1
                elif nm_pr == 'skip':
                    tao_prior_skip += 1
                else:
                    tao_prior_other += 1
                    other_pr[nm_pr] += 1
            if a < n:
                pick = cards[a]
                tgs = _lt(game, p, pick)
                sel = []
                if len(tgs) >= 1:
                    sel.append(tgs[0])
                if len(tgs) >= 2:
                    sel.append(tgs[1])
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception:
                    return og(game, p)
                return True
            return False
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
    log(f"[{seedbase}] 决策点 {ndec}（{ngames} 局）")
    log("   BC 动作分布: " + " ".join(f"{k}={v}({100.0*v/ndec:.1f}%)"
                                     for k, v in act_bc.most_common(8)))
    log("   prior 动作分布: " + " ".join(f"{k}={v}({100.0*v/ndec:.1f}%)"
                                        for k, v in act_pr.most_common(8)))
    log(f"   BC 选 tao: {tao_total}（{100.0*tao_total/ndec:.1f}% of 决策）"
        f" → 受伤时 {tao_hurt}({100.0*tao_hurt/max(1,tao_total):.1f}%)"
        f" / 满血时 {tao_full}({100.0*tao_full/max(1,tao_total):.1f}%)")
    log(f"   其中 prior 同期也选 tao: {tao_prior_same}"
        f"({100.0*tao_prior_same/max(1,tao_total):.1f}%)"
        f" | prior 选别的牌: {tao_prior_other}"
        f"({100.0*tao_prior_other/max(1,tao_total):.1f}%)"
        f" | prior 过牌: {tao_prior_skip}"
        f"({100.0*tao_prior_skip/max(1,tao_total):.1f}%)")
    if other_pr:
        log("   prior 在 BC 吃桃时改打的牌: " +
            " ".join(f"{k}={v}" for k, v in other_pr.most_common(6)))
    log("   BC 吃桃时的 (hp,maxHp) 分布: " +
        " ".join(f"{k[0]}/{k[1]}={v}" for k, v in hp_dist.most_common(8)))


def main():
    bc = make_bc451(20261127)
    run(20261127, bc, 60)
    with open('data_rl/p44x_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()
