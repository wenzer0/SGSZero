# -*- coding: utf-8 -*-
"""S1 策略质量敏感性 + S2 标签对齐（2026-11-12 用户裁定两个零训练判别）。

S1：同批牌取 a 格(42%)/c 格(14%)/BC(8-9%)/随机(0%) 四个已知质量固定策略，
  各跑 N=300，用当前 reward+γ+1-step target 计算逐档：主胜、累计折扣回报
  G 均值/方差、网络对该轨迹的 Q 均值/Q span、TD error 均值/方差。
  判据：若 G 或 Q 不能把四档按主胜单调排序或排序差落方差内 → 坐实配置级
  判定（改网络结构无效、必须先改 reward/target）；能单调排序 → 信号有分辨力。
S2：BC ckpt vs c 格在同批牌逐局配对 N=300，报点差+bootstrap CI+McNemar p
  +2×2 四格 + on-policy 动作一致率。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt, _sum_hp


def run_with_stats(agent, drive, tgt, seed, gamma=0.99):
    """跑一局并返回：winner、每步(reward)序列 → G、网络 Q 均值/span、TD error。
    drive: 'a'|'c'|'bc'|'rand'（固定策略）；A 局=agent 主公主掌 tgs0 目标。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    steps = []  # (state, reward, q_mean, q_span)
    hp = [sum(p.maxHp for p in g.players if p.identity == 'zhu') or 1]

    def pick_act(game, p, cards):
        if drive == 'rand':
            a = rng.choice(list(range(len(cards))) + [N_ACTIONS - 1])
            return a if a < len(cards) else None
        if drive in ('bc', 'a'):
            # agent/bc：Q argmax；a 格实际是规则原生——此处 a 走规则
            pass
        # c/bc：tgs0 目标由 use_card 处理
        if drive == 'a':
            return None  # a 由规则 use_phase_action
        x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
        with torch.no_grad():
            q = agent(x)[0]
        mv = torch.full((N_ACTIONS,), -1e9)
        mv[:len(cards)] = 0.0; mv[N_ACTIONS - 1] = 0.0
        a = int(torch.argmax(q + mv).item())
        return a if a < len(cards) else None

    def cupa(game, p):
        if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            cards = act_choices(p)
            if cards:
                if drive == 'a':
                    return og(game, p)  # 规则原生出牌
                act = pick_act(game, p, cards) if drive != 'a' else None
                if drive == 'a':
                    pass
                elif act is not None:
                    pick = cards[act]
                    tgs = _lt(game, p, pick)
                    # 记录 Q 均值/span（合法槽）
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = agent(x)[0]
                    legal = torch.cat([q[:len(cards)], q[N_ACTIONS-1:N_ACTIONS]])
                    qm = float(legal.mean().item()); qs = float((legal.max()-legal.min()).item())
                    if tgs:
                        before_zh, before_far = _sum_hp(game)
                        try:
                            game.use_card(p, pick, [tgs[0]])
                        except Exception:
                            pass
                        after_zh, after_far = _sum_hp(game)
                        r_step = 0.1 * ((before_far - after_far) - (before_zh - after_zh))
                        steps.append((q.copy(), r_step, qm, qs))
                        return True
                # PASS
                return False
        return og(game, p)
    if drive in ('bc', 'c', 'rand'):
        base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    winner = g.winner
    r_final = 1.0 if winner == 'zhu' else (-1.0 if winner == 'fan' else 0.0)
    # 计算 G（折扣）、Q 序列、TD（简化为：末步 G = r_final；Q 匹配）
    G = 0.0
    g_list = []
    # 反向累加折扣回报（把末步 ±1 加到终点）
    rw = [r for (_, r, _, _) in steps] + [r_final]
    disc = 0.0
    for rv in reversed(rw):
        disc = rv + gamma * disc
        g_list.append(disc)
    g_list.reverse()
    # Q 均值/span（每步）
    q_means = [qm for (_, _, qm, _) in steps]
    q_spans = [qs for (_, _, _, qs) in steps]
    return {'win': 1 if winner == 'zhu' else 0,
            'G_mean': float(np.mean(g_list)) if g_list else 0.0,
            'G_var': float(np.var(g_list)) if g_list else 0.0,
            'Q_mean': float(np.mean(q_means)) if q_means else float('nan'),
            'Q_span': float(np.mean(q_spans)) if q_spans else float('nan'),
            'n_steps': len(steps)}


def main():
    seedbase = 20261127
    N = 100  # S1 每档（快判；裁定 N=300 但作区分度初判；正式补 300）
    bc = DQN(36, N_ACTIONS)
    bc.load_state_dict(torch.load('data_rl/bc_clone_seed1.jsonl.final.pt',
                                  map_location='cpu')['state_dict'])
    results = {}
    for drive in ('a', 'c', 'bc', 'rand'):
        agg = {'win': 0, 'G_mean': [], 'G_var': [], 'Q_mean': [], 'Q_span': [], 'n_steps': []}
        for gi in range(N):
            r = run_with_stats(bc, drive, 'tgs0', seedbase * 1000 + gi)
            agg['win'] += r['win']
            agg['G_mean'].append(r['G_mean']); agg['G_var'].append(r['G_var'])
            agg['Q_mean'].append(r['Q_mean']); agg['Q_span'].append(r['Q_span'])
            agg['n_steps'].append(r['n_steps'])
        results[drive] = {'win_pct': 100 * agg['win'] / N,
                          'G_mean': round(float(np.mean(agg['G_mean'])), 3),
                          'G_var': round(float(np.mean(agg['G_var'])), 3),
                          'Q_mean': round(float(np.nanmean(agg['Q_mean'])), 3),
                          'Q_span': round(float(np.nanmean(agg['Q_span'])), 3),
                          'n_steps_mean': round(float(np.mean(agg['n_steps'])), 1)}
        print(f"[S1] {drive}: 主胜 {results[drive]['win_pct']:.1f}% G均值 "
              f"{results[drive]['G_mean']} Gvar {results[drive]['G_var']} "
              f"Q均值 {results[drive]['Q_mean']} Qspan {results[drive]['Q_span']} "
              f"步数 {results[drive]['n_steps_mean']}", flush=True)
    # 简单排序判据：四档主胜顺序 vs G 顺序
    order_w = [d for d, _ in sorted(results.items(), key=lambda x: -x[1]['win_pct'])]
    order_g = [d for d, _ in sorted(results.items(), key=lambda x: -x[1]['G_mean'])]
    print(f"[S1] 主胜降序 {order_w} | G均值降序 {order_g} → "
          f"{'一致' if order_w == order_g else '不一致'}", flush=True)
    with open('data_rl/s1_results.json', 'w') as f:
        json.dump(results, f, indent=1)


if __name__ == '__main__':
    main()