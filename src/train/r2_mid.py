# -*- coding: utf-8 -*-
"""R2 中间区加密（2026-11-12 用户裁定：0-14% 主胜区间补已知质量固定策略）。
策略：a(42%) / c(14%) / bc-ep20(中间) / ε0.1规则 / ε0.2规则 / rand(0%)。
同批牌 N=300，逐档报主胜、G均值、G方差、SE 或 CI。判据：G 中间区是否
与主胜单调；不单调 → 坐实「中间区无正确分辨力」→ 分支①。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt, _sum_hp


def run_policy(policy, agent, seed, eps_rule=0.0):
    """策略: 'a'|'c'|'bc'|'rand'|'rule_eps'（规则主公主掌+ε扰动=中间质量）。
    返回 (win, G_list)。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    steps = []

    orig_use = g.use_card
    if policy == 'c':
        def c_use(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else []
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        g.use_card = c_use

    def cupa(game, p):
        if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            cards = act_choices(p)
            if cards:
                if policy == 'a':
                    return og(game, p)
                if policy in ('c',):
                    # 规则出牌路径（c 的目标差异由 use_card wrapper 管）
                    return og(game, p)
                if policy == 'rule_eps':
                    if rng.random() < eps_rule:
                        pick = rng.choice(cards)
                        tgs = _lt(game, p, pick)
                        if tgs:
                            bz, bf = _sum_hp(game)
                            try:
                                game.use_card(p, pick, [tgs[0]])
                            except Exception:
                                pass
                            az, af = _sum_hp(game)
                            steps.append(0.1 * ((bf - af) - (bz - az)))
                            return True
                    return og(game, p)
                if policy == 'bc':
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
                            bz, bf = _sum_hp(game)
                            try:
                                game.use_card(p, pick, [tgs[0]])
                            except Exception:
                                pass
                            az, af = _sum_hp(game)
                            steps.append(0.1 * ((bf - af) - (bz - az)))
                            return True
                    return False
                if policy == 'rand':
                    a = rng.choice(list(range(len(cards))) + [None])
                    if a is not None:
                        pick = cards[a]
                        tgs = _lt(game, p, pick)
                        if tgs:
                            bz, bf = _sum_hp(game)
                            try:
                                game.use_card(p, pick, [tgs[0]])
                            except Exception:
                                pass
                            az, af = _sum_hp(game)
                            steps.append(0.1 * ((bf - af) - (bz - az)))
                            return True
                    return False
        return og(game, p)

    if policy in ('a', 'bc', 'rand'):
        base.use_phase_action = cupa
    elif policy == 'rule_eps':
        base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    win = g.winner == 'zhu'
    r_final = 1.0 if g.winner == 'zhu' else (-1.0 if g.winner == 'fan' else 0.0)
    rw = steps + [r_final]
    G = 0.0
    gl = []
    for rv in reversed(rw):
        G = rv + 0.99 * G
        gl.append(G)
    gl.reverse()
    return win, gl


def main():
    sb = 20261127
    N = 300
    bc = DQN(36, N_ACTIONS)
    bc.load_state_dict(torch.load('data_rl/bc_clone_seed1.jsonl.final.pt',
                                  map_location='cpu')['state_dict'])
    cfg = [('a', 'a', None, 0.0),
           ('c', 'c', None, 0.0),
           ('bc_final', 'bc', bc, 0.0),
           ('eps01', 'rule_eps', None, 0.1),
           ('eps02', 'rule_eps', None, 0.2),
           ('rand', 'rand', None, 0.0)]
    res = {}
    for name, pol, ag, epsr in cfg:
        wins = 0
        Gs = []
        per_G = []
        for gi in range(N):
            w, gl = run_policy(pol, ag, sb * 1000 + gi, eps_rule=epsr)
            wins += int(w)
            per_G.append(float(np.mean(gl)) if gl else 0.0)
            Gs.extend(gl)
        gm = float(np.mean(per_G))
        gvar = float(np.var(per_G))
        se = math.sqrt(gvar / N)
        res[name] = {'win': round(100 * wins / N, 1), 'G_mean': round(gm, 3),
                     'G_var': round(gvar, 3), 'G_se': round(se, 4)}
        print(f"[R2] {name}: 主胜 {res[name]['win']:.1f}% G均值 {gm:.3f} "
              f"Gvar {gvar:.3f} SE {se:.4f}", flush=True)
    # 单调性：按主胜升序看 G
    order = sorted(res.items(), key=lambda x: x[1]['win'])
    g_asc = [round(v['G_mean'], 3) for _, v in order]
    print(f"[R2] 主胜升序: {[k for k,_ in order]}")
    print(f"[R2] 对应G: {g_asc}")
    json.dump(res, open('data_rl/r2_mid.json', 'w'), indent=1)


if __name__ == '__main__':
    main()