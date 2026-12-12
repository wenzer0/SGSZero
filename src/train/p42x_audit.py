# -*- coding: utf-8 -*-
"""P42 复核（只读）：rollout 续演是否真的「续演」
疑点：_rollout_inner 执行动作后调用 g.run_full_game(...)，
而 run_full_game 第一行是 self.setup() —— setup 会重新选将/发牌/
add_player（append，不清空 players）。若如此，rollout 不是从中局快照续演，
而是在快照之上叠了一个新局（6 人 + 残牌堆）。
本脚本量化：快照前后 players 数、牌堆、手牌、胜率。
"""
import sys, os, copy, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p41_rollout import bc_action
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

OUT = []


def log(s):
    print(s, flush=True)
    OUT.append(s)


def make_snapshots(seedbase, bc, n, skip=3):
    """从 BC451 对局中采中局快照（第 skip 个 zhu 决策点起，每 3 个取一个）。"""
    snaps = []
    for gi in range(n * 6):
        if len(snaps) >= n:
            break
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        cnt = {'k': 0}
        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cnt['k'] += 1
                if cnt['k'] >= skip and cnt['k'] % 3 == 0 and len(snaps) < n:
                    snaps.append((copy.deepcopy(game), cnt['k']))
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
    return snaps


def state_of(g):
    return dict(n_players=len(g.players),
                pile=len(g.pile),
                hands=[len(p.hand) for p in g.players],
                hps=[p.hp for p in g.players],
                rnd=g.roundNumber, over=g.over)


def main():
    bc = make_bc451(20261127)
    snaps = make_snapshots(20261127, bc, 30)
    log(f"[采集] 中局快照 {len(snaps)} 个（BC451 对局，第3个zhu决策点起）")

    # --- (1) 快照前后结构对比：run_full_game 是否重设局面 ---
    g0, k = snaps[0]
    pre = state_of(g0)
    log(f"[快照] 决策点#{k} 前: players={pre['n_players']} pile={pre['pile']} "
        f"hands={pre['hands']} hps={pre['hps']} rnd={pre['rnd']} over={pre['over']}")
    gc = copy.deepcopy(g0)
    gc.strat = RuleAI(rng=random.Random(7))
    gc.run_full_game(max_rounds=60)
    post = state_of(gc)
    log(f"[快照] 跑完 run_full_game 后: players={post['n_players']} "
        f"pile={post['pile']} hands={post['hands']} hps={post['hps']} "
        f"rnd={post['rnd']} winner={gc.winner} stall={getattr(gc,'stall',None)}")
    log(f"[结论-结构] players {pre['n_players']}→{post['n_players']}；"
        f"pile {pre['pile']}→{post['pile']}；"
        f"{'局面被 setup() 重设/叠加' if post['n_players'] != pre['n_players'] else '局面延续'}")

    # --- (2) rollout 绝对胜率标定 ---
    from p41_rollout import rollout_win
    wins = 0
    stalls = 0
    for g0, _k in snaps:
        zp = [p for p in g0.players if p.identity == 'zhu'][0]
        a = bc_action(bc, g0, zp)
        if a is None:
            continue
        w = rollout_win(g0, zp, a, seed=101)
        wins += w
    log(f"[结论-胜率] rollout 绝对胜率 = {wins}/{len(snaps)} = "
        f"{100.0*wins/len(snaps):.1f}%  （真实 BC451 全局限 = 52.3%）")

    # --- (3) 对照：同样的快照，但【不重设】直接续演 ---
    # 手工跑 phaseLoop（不调 setup），zhu 侧用 RuleAI
    wins2 = 0
    ok2 = 0
    for g0, _k in snaps:
        g = copy.deepcopy(g0)
        zp = [p for p in g.players if p.identity == 'zhu'][0]
        a = bc_action(bc, g0, zp)
        if a is None:
            continue
        phys = None
        for c in (zp.hand or []):
            if c.name == a['name']:
                phys = c
                break
        if phys is None:
            continue
        tgs = _lt(g, zp, phys)
        sel = []
        if a['bits'][0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if a['bits'][1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if a['bits'][2]:
            sel.append(zp)
        try:
            g.use_card(zp, phys, sel, as_card=phys)
        except Exception as e:
            continue
        g.strat = RuleAI(rng=random.Random(101))
        try:
            g.phaseLoop(start=g.current, max_rounds=60)
        except Exception:
            continue
        ok2 += 1
        if g.winner == 'zhu':
            wins2 += 1
    log(f"[结论-对照] 不重设、直接 phaseLoop 续演: {wins2}/{ok2} = "
        f"{100.0*wins2/max(1,ok2):.1f}%")

    with open('data_rl/p42x_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()
