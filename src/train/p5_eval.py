# -*- coding: utf-8 -*-
"""P5 终评（2026-11-15）：蒸馏策略（60 维 A 臂）vs_rule（a 格原生配对臂）
追平锚 + vs_eps（本运行内重采样）主判据。同批 N=300，seedbase per seed。
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import DQN, act_choices, N_ACTIONS, _lt
from p5_bc_onpolicy import state60
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def paired(wa_list, wb_list, seed=31337):
    n = len(wa_list)
    c10 = sum(1 for a, b in zip(wa_list, wb_list) if a == 1 and b == 0)
    c01 = sum(1 for a, b in zip(wa_list, wb_list) if a == 0 and b == 1)
    c11 = sum(1 for a, b in zip(wa_list, wb_list) if a == 1 and b == 1)
    c00 = n - c10 - c01 - c11
    diffs = [a - b for a, b in zip(wa_list, wb_list)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return {'point_pt': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00),
            'mcnemar': mcnemar_p(c10, c01)}


def run_game(agent, seed, eps_b):
    """A 局 = 蒸馏 zhu（贪心 24 槽，60 维）；B 局 = 规则 zhu（eps_b=0 原生 /
    eps_b=0.2 ε 扰动）。返回 (wa_zhu, wb_zhu, eps_cnt)。"""
    # B 局
    rng = random.Random(seed)
    bbase = RuleAI(rng=rng)
    gb = DoudizhuGame(rng=rng, strat=bbase, mode='normal')
    gb.recorder = None
    ogb = bbase.use_phase_action
    eps_cnt = [0]
    if eps_b > 0:
        def cupa_eps(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < eps_b:
                    eps_cnt[0] += 1
                    pick = rng.choice(cards)
                    tgs = _lt(game, p, pick)
                    if tgs:
                        try:
                            game.use_card(p, pick, [tgs[0]])
                            return True
                        except Exception:
                            pass
            return ogb(game, p)
        bbase.use_phase_action = cupa_eps
    gb.strat = bbase
    try:
        gb.run_full_game(max_rounds=100)
    except Exception:
        pass
    wb = int(gb.winner == 'zhu')
    # A 局
    rng = random.Random(seed)
    abase = RuleAI(rng=rng)
    ga = DoudizhuGame(rng=rng, strat=abase, mode='normal')
    ga.recorder = None
    oga = abase.use_phase_action

    def cupa(game, p):
        if p.identity != 'zhu':
            return oga(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return oga(game, p)
        cards = act_choices(p)
        if not cards:
            return oga(game, p)
        x = torch.from_numpy(state60(game, p)).unsqueeze(0)
        with torch.no_grad():
            q = agent(x)[0]
        n_card = min(len(cards), N_ACTIONS - 1)
        maskv = torch.full((24,), -1e9)
        lens = []
        for ci in range(n_card):
            nt = len(_lt(game, p, cards[ci]))
            lens.append(nt)
            if nt >= 1:
                maskv[ci * 2] = 0.0
            if nt >= 2:
                maskv[ci * 2 + 1] = 0.0
        maskv[23] = 0.0
        a = int(torch.argmax(q + maskv).item())
        if a < n_card * 2:
            ci, ti = divmod(a, 2)
            pick = cards[ci]
            tgs = _lt(game, p, pick)
            if not tgs or ti >= len(tgs):
                return False
            try:
                game.use_card(p, pick, [tgs[ti]])
            except Exception:
                pass
            return True
        return False
    abase.use_phase_action = cupa
    ga.strat = abase
    try:
        ga.run_full_game(max_rounds=100)
    except Exception:
        pass
    wa = int(ga.winner == 'zhu')
    return wa, wb, eps_cnt[0]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()
    sd = torch.load(args.ckpt, map_location='cpu')['state_dict']
    in_dim = int(sd['enc.0.weight'].shape[1])
    assert in_dim == 60, in_dim
    n_disc = 2 if any(k.startswith('head_discard') for k in sd) else 0
    agent = DQN(60, 24, n_discard=n_disc)
    agent.load_state_dict(sd)

    wa_r, wb_r, wa_e, wb_e, eps_total = [], [], [], [], 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        a1, b1, _ = run_game(agent, seed, 0.0)
        a2, b2, e2 = run_game(agent, seed, 0.2)
        wa_r.append(a1); wb_r.append(b1)
        wa_e.append(a2); wb_e.append(b2)
        eps_total += e2
    pr = paired(wa_r, wb_r, seed=20261)   # vs_rule（a 格原生）
    pe = paired(wa_e, wb_e, seed=20262)   # vs_eps
    out = []
    out.append(f"[P5 终评] seedbase={args.seedbase} N={args.N}")
    out.append(f"  vs_rule（a 格原生配对臂）: A胜={100*sum(wa_r)/len(wa_r):.1f}% "
               f"B胜={100*sum(wb_r)/len(wb_r):.1f}% | "
               f"点差 {pr['point_pt']:+.1f}pt CI[{pr['ci'][0]:+.1f},{pr['ci'][1]:+.1f}] "
               f"| 2×2(AA={pr['cnt'][0]},AB={pr['cnt'][1]},BA={pr['cnt'][2]},"
               f"BB={pr['cnt'][3]}) McNemar={pr['mcnemar']:.3e} "
               f"| 追平锚(a 格 42.0% 配对 CI 含 0)="
               f"{'成立' if pr['ci'][0] <= 0 <= pr['ci'][1] else '未达'}")
    out.append(f"  vs_eps（本运行内重采样）: A胜={100*sum(wa_e)/len(wa_e):.1f}% "
               f"B胜={100*sum(wb_e)/len(wb_e):.1f}% | "
               f"点差 {pe['point_pt']:+.1f}pt CI[{pe['ci'][0]:+.1f},{pe['ci'][1]:+.1f}] "
               f"| 2×2(AA={pe['cnt'][0]},AB={pe['cnt'][1]},BA={pe['cnt'][2]},"
               f"BB={pe['cnt'][3]}) McNemar={pe['mcnemar']:.3e} "
               f"| ε扰动实际={eps_total} | 主判据(CI 下界>0)="
               f"{'成立' if pe['ci'][0] > 0 else '未达'}")
    text = "\n".join(out)
    with open(f'data_rl/p5_eval_{args.seedbase}.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()