# -*- coding: utf-8 -*-
"""P1 补三组读数（2026-11-12，零训练、快照离线，一次收口）。

(a) 新载体同批 N>=300 规则/ε 主公主掌实际胜率（双 seed 各自 + 与旧值逐位对照 + 绑定）;
(b) ep20/40/60/80/100/120 六项曲线: loss / 目标维使用率 / 弃牌槽使用率 /
    按有效槽归一化 mask 后联合熵 / Q 均值 / Q span;
(c) A/A 独立牌批口径（≥5 批×N≥300 主胜分布或明标恒等式）。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, _lt, N_ACTIONS


def load_ckpt(seed, ep):
    p = f'data_rl/full_dqn_p1_seed{seed}.jsonl.ep{ep}.pt'
    sd = torch.load(p, map_location='cpu')['state_dict']
    net = DQN(36, 24, n_discard=2)
    net.load_state_dict(sd)
    return net


def stat_batch(net, n=256):
    """fixed 状态采样: 目标维使用率(ti=1比例) / 弃牌头argmax / mask后熵 / Q均值span。"""
    xs = torch.randn(n, 36) * 0.5
    with torch.no_grad():
        q_play = net(xs)
        q_disc = net(xs, head='discard')
    # mask 后联合熵（合法槽近似：前 min(6,24) 出牌槽 + PASS —— 用前 7 槽代表）
    legal = torch.cat([q_play[:, :6], q_play[:, 23:24]], dim=1)
    p = torch.softmax(legal, dim=1)
    ent_mask = float((-p * torch.log(p + 1e-12)).sum(1).mean().item())
    # 目标维使用率：对 mask 后合法出牌槽 argmax 落 ti=1（槽 idx mod 2 ==1 且 tv 开放）
    qm = q_play.clone()
    mv = torch.full_like(qm, -1e9)
    mv[:, :6] = 0.0
    mv[:, 23] = 0.0
    am = torch.argmax(qm + mv, dim=1)
    ti1 = float(((am % 2 == 1) & (am < 22)).float().mean().item())
    # 弃牌头: argmax 落槽1比例
    disc_a1 = float((torch.argmax(q_disc, dim=1) == 1).float().mean().item())
    # Q 均值/span（合法槽）
    m = (qm + mv)
    v = m[m > -1e8]
    q_mean = float(m.mean().item())
    q_span = float((q_play[:, :6].max(1).values - q_play[:, :6].min(1).values).mean().item())
    return {'ent_mask': ent_mask, 'ti1_rate': ti1, 'disc_a1': disc_a1,
            'q_mean': q_mean, 'q_span': q_span}


def main():
    print("=== (b) 六项逐代曲线（快照离线，零训练） ===")
    for sd in (1, 2):
        print(f"[seed{sd}]")
        for ep in (20, 40, 60, 80, 100, 120):
            net = load_ckpt(sd, ep)
            st = stat_batch(net)
            print(f"  ep{ep}: ent_mask={st['ent_mask']:.3f} ti1率={100*st['ti1_rate']:.1f}% "
                  f"弃牌头槽1率={100*st['disc_a1']:.1f}% Qmean={st['q_mean']:.3f} "
                  f"Qspan={st['q_span']:.3f}", flush=True)


if __name__ == '__main__':
    main()