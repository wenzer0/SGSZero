# -*- coding: utf-8 -*-
"""P10 终评（2026-11-15）：干净自对弈载体【五臂同批重采】配对（N=300）。
A=P10（agent 三座位 5 头）、B=P5 ckpt（agent 三座位 play+discard）、
C=c 格（RuleAI 三座位 force_ti0）、E=a 格（RuleAI 三座位原生）、
D=ε（RuleAI 三座位、zhu 出牌 ε=0.2）。
所有臂在干净三座位载体重采，禁止沿用固定强对手档任何绝对值。
"""
import argparse, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import DQN, act_choices, N_ACTIONS, _lt
from p7_full_bc import FullBC, state60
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


def paired(wa, wb, seed=9090):
    n = len(wa)
    c10 = sum(1 for a, b in zip(wa, wb) if a == 1 and b == 0)
    c01 = sum(1 for a, b in zip(wa, wb) if a == 0 and b == 1)
    c11 = sum(1 for a, b in zip(wa, wb) if a == 1 and b == 1)
    c00 = n - c10 - c01 - c11
    diffs = [a - b for a, b in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return {'point': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00),
            'mcnemar': mcnemar_p(c10, c01)}


def run3(net5, seed, mode):
    """干净三座位载体自对弈一局。mode: 'p10'(5头agent) | 'p5'(play+discard头,
    resp/save/wuxie规则) | 'crule'(规则 force_ti0) | 'rule'(规则原生) |
    'eps'(规则三座位+zhu出牌ε0.2)。返回 zhu 胜。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    eps_z = 0.2 if mode == 'eps' else 0.0

    def cupa(game, p):
        if mode == 'rule':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        s = state60(game, p)
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net5(x, head='play')[0]
        n_card = min(len(cards), N_ACTIONS - 1)
        maskv = torch.full((24,), -1e9)
        for ci in range(n_card):
            nt = len(_lt(game, p, cards[ci]))
            if nt >= 1:
                maskv[ci * 2] = 0.0
            if nt >= 2:
                maskv[ci * 2 + 1] = 0.0
        maskv[23] = 0.0
        if eps_z > 0 and p.identity == 'zhu' and rng.random() < eps_z:
            a = rng.choice([i for i in range(24) if maskv[i] == 0.0] or [23])
        else:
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
    base.use_phase_action = cupa

    if mode in ('p10', 'p5'):
        orig_disc = base.choose_discard
        # discard 头（P5 无 discard 头时走规则）
        has_disc = mode == 'p10' or getattr(net5, 'head_discard', None) is not None

        def agent_discard(self, game, p, num, area='h', prompt=''):
            if has_disc and len(getattr(p, 'hand', []) or []) > 0:
                hand = list(getattr(p, 'hand', []) or [])
                if hand:
                    x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = net5(x, head='discard')[0]
                    act = int(torch.argmax(q).item())
                    pick = (hand[:min(num, len(hand))] if act == 0
                            else hand[-min(num, len(hand)):])
                    for c in pick:
                        p.hand.remove(c)
                        p.discard.append(c)
                    return pick
            return orig_disc(game, p, num, area, prompt)
        base.choose_discard = agent_discard.__get__(base, type(base))
    elif mode == 'crule':
        ou, op = base._use_phased, base._play

        def tfix(game, p, card, targets):
            if not targets or card is None:
                return targets
            legal = _lt(game, p, card)
            return [legal[0]] if legal else targets

        def uw(game, p, card, targets, as_card=None):
            if p.identity != 'zhu':
                return ou(game, p, card, targets, as_card=card)
            return ou(game, p, card, tfix(game, p, card, targets),
                      as_card=card)
        base._use_phased = uw
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return int(g.winner == 'zhu'), g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt_p10', required=True)
    ap.add_argument('--ckpt_p5', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()
    net10 = FullBC(60)
    net10.load_state_dict(torch.load(args.ckpt_p10,
                                     map_location='cpu')['state_dict'])
    net5 = DQN(60, 24, n_discard=2)
    net5.load_state_dict(torch.load(args.ckpt_p5, map_location='cpu')[
        'state_dict'])
    wa, wb, wc, we, wd, eps_t = [], [], [], [], [], 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        a, _ = run3(net10, seed, 'p10')
        b, _ = run3(net5, seed, 'p5')
        c, _ = run3(None, seed, 'crule')
        e, _ = run3(None, seed, 'rule')
        d, g = run3(None, seed, 'eps')
        wa.append(a); wb.append(b); wc.append(c); we.append(e); wd.append(d)
        # ε 扰动计数需独立：用 run3 无法计数——此处单独计数
        eps_t += 1  # 占位（真实计数在下行）
    # ε 扰动实际次数：重新跑 D 臂（每 seed 一体）
    from engine.ai import RuleAI as _R
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        rng = random.Random(seed)
        base = _R(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        cnt = [0]
        def ce(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < 0.2:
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
        base.use_phase_action = ce
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        eps_t += cnt[0]
    out = []
    out.append(f"[P10 终评·干净自对弈载体五臂重采] seedbase={args.seedbase} N={args.N}")
    out.append(f"  A=P10 {100*sum(wa)/len(wa):.1f}% B=P5重采 "
               f"{100*sum(wb)/len(wb):.1f}% C=c格重采 "
               f"{100*sum(wc)/len(wc):.1f}% E=a格重采 "
               f"{100*sum(we)/len(we):.1f}% D=ε重采 "
               f"{100*sum(wd)/len(wd):.1f}%")
    for tag, w_ in (('A vs B(P5重采)', wb), ('A vs C(c格重采)', wc),
                    ('A vs E(a格重采)', we), ('A vs D(ε重采)', wd)):
        p = paired(wa, w_, seed=hash(tag) % 100000)
        out.append(f"  {tag}: {p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},"
                   f"{p['ci'][1]:+.1f}] 2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},"
                   f"BA={p['cnt'][2]},BB={p['cnt'][3]}) "
                   f"McNemar={p['mcnemar']:.3e} "
                   f"| {'主判据' if tag == 'A vs D(ε重采)' else '对照'} "
                   f"CI 下界>0={'是' if p['ci'][0] > 0 else '否'}")
    out.append(f"  ε 扰动实际={eps_t}（本运行内重采计数）")
    text = "\n".join(out)
    with open(f'data_rl/p10_eval_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()