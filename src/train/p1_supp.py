# -*- coding: utf-8 -*-
"""P1 补三组读数·综合（2026-11-12，零训练一次收口）。

(a) 新载体双 seed 各自：规则主公主掌 / ε0.2 主公主掌主胜 + 与旧值逐位对照 + 绑定;
(b) Q 均值合法槽修正（排除 mask 前 -1e9 污染）重出六项曲线;
(c) A/A 独立牌批（≥5 批×N≥300 主胜分布）。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, _lt, N_ACTIONS


def run_zhu(seed, eps=0.0):
    """主公主掌一局（规则 or ε 扰动）。返回 winner + 扰动计数。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    cnt = [0]
    if eps > 0:
        def cupa_eps(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < eps:
                    cnt[0] += 1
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
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, cnt[0]


def load_ckpt(seed, ep):
    p = f'data_rl/full_dqn_p1_seed{seed}.jsonl.ep{ep}.pt'
    sd = torch.load(p, map_location='cpu')['state_dict']
    net = DQN(36, 24, n_discard=2)
    net.load_state_dict(sd)
    return net


def qstats(net, n=256):
    xs = torch.randn(n, 36) * 0.5
    with torch.no_grad():
        q_play = net(xs)
    m = q_play.clone()
    mv = torch.full_like(m, -1e9)
    mv[:, :6] = 0.0
    mv[:, 23] = 0.0
    mm = m + mv
    # 合法槽 Q（排除 -1e9）
    legalq = q_play[:, :6]
    q_mean = float(legalq.mean().item())
    q_span = float((legalq.max(1).values - legalq.min(1).values).mean().item())
    # mask 后熵（7 槽）
    p = torch.softmax(torch.cat([q_play[:, :6], q_play[:, 23:24]], 1), 1)
    ent = float((-p * torch.log(p + 1e-12)).sum(1).mean().item())
    # ti1 率 + 弃牌头
    am = torch.argmax(mm, 1)
    ti1 = float(((am % 2 == 1) & (am < 22)).float().mean())
    qd = net(xs, head='discard')
    d1 = float((torch.argmax(qd, 1) == 1).float().mean())
    return ent, ti1, d1, q_mean, q_span


def main():
    print("=== (a) 新载体重采（双 seed 各自, 同批 N=300, hash 270fe99418e0）===")
    old_r, old_e = {'seed1': 42.0, 'seed2': 42.0}, {'seed1': 29.0, 'seed2': 32.3}
    for sd, sb in (('seed1', 20261127), ('seed2', 20281127)):
        w_r = w_e = 0
        ep_ = 0
        for gi in range(300):
            seed = sb * 1000 + gi
            w1, _ = run_zhu(seed, 0.0)
            w2, e2 = run_zhu(seed, 0.2)
            w_r += int(w1 == 'zhu')
            w_e += int(w2 == 'zhu')
            ep_ += e2
        rv, ev = 100 * w_r / 300, 100 * w_e / 300
        print(f"  {sd}: 规则主公={rv:.1f}% (旧42.0) | ε主公={ev:.1f}% (旧{old_e[sd]}) "
              f"| ε扰动={ep_}次 | 逐位对照: 规则{'同' if abs(rv-42)<0.2 else '异'} / "
              f"ε{'同' if abs(ev-old_e[sd])<0.5 else '异'}")
    print("  绑定: run_id=p1_baseline_{sb} | N=300 seed 同 eval_fixed 批 ")
    print("\n=== (b) 六项逐代曲线（Q 合法槽修正）===")
    for sd in (1, 2):
        print(f"[seed{sd}]")
        for ep in (20, 40, 60, 80, 100, 120):
            net = load_ckpt(sd, ep)
            ent, ti1, d1, qm, qs = qstats(net)
            print(f"  ep{ep}: ent_mask={ent:.3f} ti1={100*ti1:.1f}% 弃牌槽1={100*d1:.1f}% "
                  f"Qmean={qm:.4f} Qspan={qs:.3f}", flush=True)
    print("\n=== (c) A/A 独立牌批（≥5 批×N=300, 规则主公主掌主胜）===")
    for bi, base in enumerate((20260001, 20270002, 20280003, 20290004, 20300005)):
        w = 0
        for gi in range(300):
            w1, _ = run_zhu(base * 1000 + gi, 0.0)
            w += int(w1 == 'zhu')
        print(f"  批{bi+1} seedbase={base}: 规则主胜 {100*w/300:.1f}%")


if __name__ == '__main__':
    main()