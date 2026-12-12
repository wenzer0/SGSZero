# -*- coding: utf-8 -*-
"""P7 终评（2026-11-15）：五臂同批逐局配对（N=300）。
A=P7 全接管面 BC；B=P5 基线（历史主胜 9.7%，同批重测）；
C=c 格 force_ti0（14.7%）；D=ε 扰动主公（本运行内重采样）；E=a 格规则原生。
判据 16d：A vs B / C / E 配对点差 CI、2×2(AA,AB,BA,BB)、McNemar；
A vs D = 主判据（CI 下界>0）。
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


def paired(wa, wb, seed=8080):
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


def run_agent7(ckpt, seed):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = FullBC(60)
    net.load_state_dict(sd)
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        x = torch.from_numpy(state60(game, p)).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='play')[0]
        n_card = min(len(cards), N_ACTIONS - 1)
        maskv = torch.full((24,), -1e9)
        for ci in range(n_card):
            nt = len(_lt(game, p, cards[ci]))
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
    base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return int(g.winner == 'zhu')


def run_p5(ckpt, seed):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    ag = DQN(60, 24, n_discard=2)
    ag.load_state_dict(sd)
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        x = torch.from_numpy(state60(game, p)).unsqueeze(0)
        with torch.no_grad():
            q = ag(x)[0]
        n_card = min(len(cards), N_ACTIONS - 1)
        maskv = torch.full((24,), -1e9)
        for ci in range(n_card):
            nt = len(_lt(game, p, cards[ci]))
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
    base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return int(g.winner == 'zhu')


def run_crule(seed):
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    ou = base._use_phased
    op = base._play

    def tgt_fix(game, p, card, targets):
        if not targets or card is None:
            return targets
        legal = _lt(game, p, card)
        return [legal[0]] if legal else targets

    def uw(game, p, card, targets, as_card=None):
        if p.identity != 'zhu':
            return ou(game, p, card, targets, as_card=card)
        return ou(game, p, card, tgt_fix(game, p, card, targets), as_card=card)

    def up(game, p, card_combo, targets):
        if p.identity != 'zhu':
            return op(game, p, card_combo, targets)
        phys, virt = card_combo
        eff = virt if virt is not None else (phys[0] if phys else None)
        return op(game, p, card_combo, tgt_fix(game, p, eff, targets))
    base._use_phased = uw
    base._play = up
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return int(g.winner == 'zhu')


def run_rule(seed):
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return int(g.winner == 'zhu')


def run_eps(seed, eps=0.2):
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
    return int(g.winner == 'zhu'), cnt[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt_p7', required=True)
    ap.add_argument('--ckpt_p5', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()
    wa7, wa5, wc, we, wd, eps_t = [], [], [], [], [], 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        wa7.append(run_agent7(args.ckpt_p7, seed))
        wa5.append(run_p5(args.ckpt_p5, seed))
        wc.append(run_crule(seed))
        we.append(run_rule(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    out = []
    out.append(f"[P7 终评] seedbase={args.seedbase} N={args.N}")
    out.append(f"  A=P7 {100*sum(wa7)/len(wa7):.1f}% B=P5 {100*sum(wa5)/len(wa5):.1f}% "
               f"C=c格 {100*sum(wc)/len(wc):.1f}% E=a格 {100*sum(we)/len(we):.1f}% "
               f"D=ε {100*sum(wd)/len(wd):.1f}%")
    for tag, wb in (('A vs B(P5)', wa5), ('A vs C(c格)', wc),
                    ('A vs E(a格)', we), ('A vs D(ε)', wd)):
        p = paired(wa7, wb, seed=hash(tag) % 100000)
        ci_ok = p['ci'][0] > 0
        out.append(f"  {tag}: {p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},"
                   f"{p['ci'][1]:+.1f}] 2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},"
                   f"BA={p['cnt'][2]},BB={p['cnt'][3]}) "
                   f"McNemar={p['mcnemar']:.3e} "
                   f"| {'CI 下界>0' if tag != 'A vs D(ε)' else '主判据(CI 下界>0)'}="
                   f"{'是' if ci_ok else '否'}")
    out.append(f"  ε扰动实际={eps_t}（本运行内重采样）")
    text = "\n".join(out)
    with open(f'data_rl/p7_eval_{args.seedbase}.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()