# -*- coding: utf-8 -*-
"""Z1/Z2（2026-11-12，零训练纯评估）。

Z1：同批牌三策略（c=规则出牌+tgs0、eps=ε扰动主公、a=规则+规则目标）两两
  直接逐局配对，坐实 14% < 29/32.3% < 42%；并报 ε 扰动实际发生次数。
Z2：五档（shape/centered/bc/expl/decouple）ep120 同批两两直接逐局配对矩阵。
"""
import argparse, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt, _sum_hp


def run_arm(which, agent, seed, eps=0.0, count_eps=False):
    """跑一局 A 臂（主公主掌按 which）。返回 (winner_zhu, eps_perturbations)。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    eps_cnt = [0]
    # c 臂：规则出牌但目标强制 tgs0；eps 臂：主公 ε 扰动；a/bc: 原生/agent
    if which == 'c':
        orig_use = g.use_card
        def c_use(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else []
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = c_use
    elif which == 'eps':
        def cupa_eps(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < eps:
                    eps_cnt[0] += 1
                    pick = rng.choice(cards)
                    tgs = _lt(game, p, pick)
                    if tgs:
                        try:
                            game.use_card(p, pick, [tgs[0]])
                            return True
                        except Exception:
                            pass
            return og(game, p)
        base.use_phase_action = cupa_eps
    elif which == 'bc':
        def cupa_bc(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = agent(x)[0]
                    mv = torch.full((N_ACTIONS,), -1e9)
                    mv[:len(cards)] = 0.0; mv[N_ACTIONS - 1] = 0.0
                    a = int(torch.argmax(q + mv).item())
                    if a < len(cards):
                        pick = cards[a]
                        tgs = _lt(game, p, pick)
                        if tgs:
                            try:
                                game.use_card(p, pick, [tgs[0]])
                                return True
                            except Exception:
                                pass
                    return False
            return og(game, p)
        base.use_phase_action = cupa_bc
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return (g.winner == 'zhu'), eps_cnt[0]


def paired(cfgA, cfgB, seedbase, N, agents=None):
    """同批两臂直接逐局配对。cfg=(which, eps)。返回点差/CI/McNemar/2x2。"""
    agents = agents or {}
    diffs = []
    wA = wB = 0
    cnt = {'aa': 0, 'ab': 0, 'ba': 0, 'bb': 0}
    eps_total = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        a, e1 = run_arm(cfgA[0], agents.get(cfgA[0]), seed, eps=cfgA[1], count_eps=True)
        b, e2 = run_arm(cfgB[0], agents.get(cfgB[0]), seed, eps=cfgB[1], count_eps=True)
        if cfgA[0] == 'eps':
            eps_total += e1
        if cfgB[0] == 'eps':
            eps_total += e2
        ai = 1 if a else 0
        bi = 1 if b else 0
        wA += ai; wB += bi
        diffs.append(ai - bi)
        cnt[f'{ai}{bi}'] = cnt.get(f'{ai}{bi}', 0) + 1
    b1, c1 = cnt.get('10', 0), cnt.get('01', 0)
    d = (b1 - c1) / N
    rng = random.Random(888)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    p = 0.0
    n18 = b1 + c1
    for k in range(b1, n18 + 1):
        p += math.comb(n18, k) * (0.5 ** n18)
    p = min(1.0, 2.0 * p)
    return {'A_win': 100 * wA / N, 'B_win': 100 * wB / N,
            'point': 100 * d, 'ci': [100 * bs[100], 100 * bs[3900]],
            'mcnemar': p, 'cnt': cnt, 'eps_total': eps_total}


def main():
    N = 300
    sb = 20261127
    agents = {}
    for name, f in (('bc', 'data_rl/bc_clone_seed1.jsonl.final.pt'),):
        a = DQN(36, N_ACTIONS)
        a.load_state_dict(torch.load(f, map_location='cpu')['state_dict'])
        agents['bc'] = a
    # Z1：同批三策略两两
    print("===== Z1 同批三策略配对 (N=%d, seedbase=%d) =====" % (N, sb))
    for an, bnn, ca, cb in (('c', 'eps', ('c', 0.0), ('eps', 0.2)),
                            ('eps', 'a', ('eps', 0.2), ('a', 0.0)),
                            ('c', 'a', ('c', 0.0), ('a', 0.0))):
        r = paired(ca, cb, sb, N, agents)
        print(f"[Z1] {an} vs {bnn}: A {r['A_win']:.1f}% B {r['B_win']:.1f}% "
              f"点差 {r['point']:+.1f}pt CI[{r['ci'][0]:.1f},{r['ci'][1]:.1f}] "
              f"McNemar {r['mcnemar']:.1e} 2x2={list(r['cnt'].values())} "
              f"(ε扰动总次数={r['eps_total']})", flush=True)
    # 单臂主胜（三策略各 N=300，同批）
    print("===== Z1 单臂主胜（同批同 N） =====")
    for w, eps in (('c', 0.0), ('eps', 0.2), ('a', 0.0)):
        wins = 0
        for gi in range(N):
            w1, _ = run_arm(w, agents.get(w), sb * 1000 + gi, eps=eps)
            wins += int(w1)
        print(f"  {w}: {100 * wins / N:.1f}%", flush=True)


if __name__ == '__main__':
    main()