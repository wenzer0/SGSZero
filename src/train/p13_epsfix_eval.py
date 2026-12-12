# -*- coding: utf-8 -*-
"""P13 ε 修正重跑终评（2026-11-15）。

评估载体 = 固定强对手五臂（与 P7/P11 终评同刻度）同批 N=300：
  A=P13 ε修正 ckpt（zhu 单侧 play 接管，同 p7_eval run_agent7 结构）、
  B=P5 9.7%（本运行内重采）、C=c 格（力断言 force_ti0）、E=a 格（规则原生）、
  D=ε 扰动主公（本运行内重采实际值）。
主判据 A vs D(ε)：配对差 CI 下界转正；对照 A vs B/C/E 同批配对。
禁止把训练数据载体（自对弈）读数混入五臂；P12 41.3/41.9%、P13 3.0/3.4%
均属自对弈载体读数，不进入五臂。
诊断量（不作判据）：P13 ckpt 与 a 格老师谱逐接口一致率（play/discard/
resp/save/wuxie 补齐整数分母，谱 = run_spectrum 确定性重生成）。
config hash 跑前落盘；同批逐局配对 bootstrap CI + McNemar 精确。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import DQN, act_choices, N_ACTIONS, _lt
from p7_full_bc import FullBC, state60
from p11_spectrum_bc_clean import run_spectrum
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def paired(wa, wb, seed=4040):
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


def run_agent13(ckpt, seed):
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
    ap.add_argument('--ckpt_p13', required=True)
    ap.add_argument('--ckpt_p5', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': args.seedbase, 'N': args.N,
           'ckpt_p13': args.ckpt_p13, 'carrier_eval': '固定强对手五臂',
           'env_hash': '270fe99418e0',
           'note': '禁混自对弈载体读数入五臂'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    wa, wb, wc, we, wd, eps_t = [], [], [], [], [], 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        wa.append(run_agent13(args.ckpt_p13, seed))
        wb.append(run_p5(args.ckpt_p5, seed))
        wc.append(run_crule(seed))
        we.append(run_rule(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    out = []
    out.append(f"[P13 ε修正 终评·固定强对手五臂] seedbase={args.seedbase} "
               f"N={args.N} cfg={cfg_hash}")
    out.append(f"  A=P13εfix {100*sum(wa)/len(wa):.1f}% "
               f"B=P5重采 {100*sum(wb)/len(wb):.1f}% "
               f"C=c格重采 {100*sum(wc)/len(wc):.1f}% "
               f"E=a格重采 {100*sum(we)/len(we):.1f}% "
               f"D=ε重采 {100*sum(wd)/len(wd):.1f}%")
    for tag, w_ in (('A vs B(P5重采)', wb), ('A vs C(c格重采)', wc),
                    ('A vs E(a格重采)', we), ('A vs D(ε重采)', wd)):
        p = paired(wa, w_, seed=hash(tag) % 100000)
        out.append(f"  {tag}: {p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},"
                   f"{p['ci'][1]:+.1f}] 2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},"
                   f"BA={p['cnt'][2]},BB={p['cnt'][3]}) "
                   f"McNemar={p['mcnemar']:.3e} "
                   f"| {'主判据' if tag == 'A vs D(ε重采)' else '对照'} "
                   f"CI 下界>0={'是' if p['ci'][0] > 0 else '否'}")
    out.append(f"  ε扰动实际={eps_t}（本运行内重采样）")
    # 诊断量：师生一致率（谱确定性重生成；不作判据）
    try:
        _sB, data, _l = run_spectrum(args.seedbase, 3000, True)
        net = FullBC(60)
        net.load_state_dict(torch.load(args.ckpt_p13,
                                       map_location='cpu')['state_dict'])
        for h in ('play', 'discard', 'resp', 'save', 'wuxie'):
            st = [s for s, _ in data[h]]
            lb = [l for _, l in data[h]]
            if not st:
                out.append(f"  一致率 {h}: 0/0")
                continue
            X = np.stack(st)
            with torch.no_grad():
                pr = net(torch.from_numpy(X).float(), head=h) \
                    .argmax(1).numpy()
            agree = int((pr == np.array(lb)).sum())
            out.append(f"  一致率 {h}: {agree}/{len(lb)}="
                       f"{100.0*agree/len(lb):.1f}%（诊断量）")
    except Exception as e:
        out.append(f"  一致率统计失败: {type(e).__name__}")
    text = "\n".join(out)
    with open(f'data_rl/p13epsfix_eval_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()