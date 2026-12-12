# -*- coding: utf-8 -*-
"""S1 修正版：四臂固定策略各 N=300 同批，per-step 记录 G/Q/TD（零训练）。"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt, _sum_hp


def policy_index(drive, cards):
    if drive == 'rand':
        return random.choice(list(range(len(cards))) + [None])
    return None  # a/c/bc 由外部驱动


def run_once(drive, agent, seed):
    """返回 (winner, steps) steps=[(G_i)] γ=0.99（用 per-step shaping + 末步±1）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    step_rewards = []
    q_log = []
    # c 臂：规则出牌但目标强制 tgs0（only zhu use_card 覆盖）
    orig_use = g.use_card
    if drive == 'c':
        def c_use(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else []
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = c_use

    def drive_use(game, p, cards):
        # 返回 (action_idx_or_None, did_use)
        if drive == 'a' or drive == 'c':
            # 规则出牌（a 原生 targets 或 c tgs0 目标）——两者都走规则 use_phase_action
            return None
        if drive == 'bc':
            x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
            with torch.no_grad():
                q = agent(x)[0]
            mv = torch.full((N_ACTIONS,), -1e9)
            mv[:len(cards)] = 0.0; mv[N_ACTIONS - 1] = 0.0
            a = int(torch.argmax(q + mv).item())
            q_log.append((float(q[a].item()),
                          float((q[:max(1,len(cards))].max() - q[:max(1,len(cards))].min()).item())))
            return a if a < len(cards) else None
        if drive == 'rand':
            a = rng.choice(list(range(len(cards))) + [None])
            return a

    def cupa(game, p):
        if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            cards = act_choices(p)
            if cards:
                if drive in ('a', 'c'):
                    # 规则出牌（c 的目标差异由外部 engine 处理；此处流程同 a）
                    r = og(game, p)
                    return r
                act = drive_use(game, p, cards)
                if act is not None:
                    pick = cards[act]
                    tgs = _lt(game, p, pick)
                    if tgs:
                        bz, bf = _sum_hp(game)
                        try:
                            game.use_card(p, pick, [tgs[0]])
                        except Exception:
                            pass
                        az, af = _sum_hp(game)
                        r_step = 0.1 * ((bf - af) - (bz - az))
                        step_rewards.append(r_step)
                        return True
                return False
        return og(game, p)

    if drive in ('bc', 'rand'):
        base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    winner = g.winner
    r_final = 1.0 if winner == 'zhu' else (-1.0 if winner == 'fan' else 0.0)
    rw = step_rewards + [r_final]
    G = 0.0
    g_list = []
    for rv in reversed(rw):
        G = rv + 0.99 * G
        g_list.append(G)
    g_list.reverse()
    return {'win': winner == 'zhu', 'G': g_list, 'q': q_log}


def main():
    seedbase = 20261127
    N = 300
    agent = DQN(36, N_ACTIONS)
    agent.load_state_dict(torch.load('data_rl/bc_clone_seed1.jsonl.final.pt',
                                     map_location='cpu')['state_dict'])
    res = {}
    for drive in ('a', 'c', 'bc', 'rand'):
        wins = 0
        Gs = []
        qs = []
        for gi in range(N):
            r = run_once(drive, agent, seedbase * 1000 + gi)
            wins += int(r['win'])
            Gs.extend(r['G'])
            qs.extend(r['q'])
        G_mean = float(np.mean(Gs)) if Gs else float('nan')
        G_var = float(np.var(Gs)) if Gs else float('nan')
        q_mean = float(np.mean([q[0] for q in qs])) if qs else float('nan')
        q_span = float(np.mean([q[1] for q in qs])) if qs else float('nan')
        res[drive] = {'win_pct': round(100 * wins / N, 1),
                      'G_mean': round(G_mean, 3), 'G_var': round(G_var, 3),
                      'Q_mean': round(q_mean, 3), 'Q_span': round(q_span, 3),
                      'n': N}
        print(f"[S1] {drive}: 主胜 {100*wins/N:.1f}% G均值 {G_mean:.3f} "
              f"Gvar {G_var:.3f} Q均值 {q_mean:.3f} Qspan {q_span:.3f}", flush=True)
    ow = ' > '.join(sorted(res, key=lambda k: -res[k]['win_pct']))
    og = ' > '.join(sorted(res, key=lambda k: res[k]['G_mean']))
    print(f"[S1] 主胜降序: {ow}", flush=True)
    print(f"[S1] G均值降序(小→大): {og}", flush=True)
    with open('data_rl/s1_fixed.json', 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()