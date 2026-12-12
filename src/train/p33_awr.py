# -*- coding: utf-8 -*-
"""P33：AWR 强度 sweep（2026-11-15 执行令；w∈{3,10,30}、现 1 作锚不重跑）。

唯一变量 = AWR 强度 w（loss_p = −w·A·logπ，A=G−V 的 batch z-score）；
其余全冻结：分离值头 + 真 TD（V←r+γV(s′) 掩码）+ 行为=net + BC451
初始化 + γ0.9/lr1e-3/25 局每代 + 逐代五臂 N=300 + 逐代快照先落盘。
护栏（硬）：任代 per-action 一致率 <90% 或 profile <21.6（基线 30.91 的
70%）→ 该权重判【毁策略头】立即停、不等全 5 代。
判据分层（写死）：
  ① 保底 = 不劣于 BC451 −5pt（47.3/53.3，A 五臂 ≥ 该线）；
  ② 目标 = 与 prior 57.3/59.7 同批逐局配对 CI 下界 >0；
  a 格 / ε 仅对照臂、不得当达标线。
件D（s1 ep5 核验，零成本）：N≥200 重放 s1 ep5 ckpt 报 32% 的 95% CI，
只写脚注、不作分叉依据。
件B（零成本）：每档报 per-action 一致率、within-profile、loss_p、
grad_norm、单步‖Δw‖/‖w‖、策略头相对 BC451 权重 L2。
硬终止：三档均触发护栏或均不能保底 → 交把关方项目级结论。
统计功效护栏：分辨 0.4pt（p≈0.52）需 N≈244,608 局——超过算力两个数量级，
此类判据作废（本批不设 ±0.4 类判据）；s1 ep5 32% 距 40% 仅 0.8 SD、非反证。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p21_bc import train_eval
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from p32_vd_awr import main_per_action, profile_median
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
EPOCHS = 5
LR = 1e-3
GAMMA = 0.9
EPS0 = 0.05
EVAL_N = 300
GUARD_PA = 90.0
GUARD_PROFILE = 21.6        # 30.91 的 70%


def run_prior_arm(seed):
    """prior_decide 单局（目标配对臂）。"""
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
        pr = prior_decide(game, p)
        if pr is None:
            return False
        ci, bits = pr
        if ci == 11 or ci >= len(cards):
            return False
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception:
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def run_A_arm(net, seed):
    """net 策略头单局（保底/目标 A 臂）。"""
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
        s = seq_encode(game, p, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='policy')[0]
        n_card = len(cards)
        m0 = torch.full((PLAY_DIM,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a_type = int(torch.argmax(q[:PLAY_DIM] + m0).item())
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        for j in range(3):
            ro = float(q[PLAY_DIM + 3 * ci + j])
            if j == 0 and len(tgs) >= 1 and ro > 0:
                sel.append(tgs[0])
            elif j == 1 and len(tgs) >= 2 and ro > 0:
                sel.append(tgs[1])
            elif j == 2 and ro > 0:
                sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception:
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def paired_ci(wa, wp, seed=8800):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wp) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wp) if u == 0 and v == 1)
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wa, wp)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return (100.0 * (c10 - c01) / n, (100.0 * bs[100], 100.0 * bs[3900]))


def one_epoch_awr(net, opt, seedbase, ep, w):
    """单代训练：值头 TD + AWR（权重 w）。返回 (wins, games, lv, lp, gn, rel)。"""
    eps = EPS0 * (1.0 - ep / (EPOCHS - 1))
    wins = 0
    games = 0
    traj = []
    for gi in range(GPE):
        seed = seedbase * 1000 + ep * 100 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        sa, shp = [], []
        def note(game, p, bo, be):
            ow = sum(q.hp for q in game.alive_players()
                     if q.identity == p.identity)
            en = sum(q.hp for q in game.alive_players()
                     if q.identity != p.identity)
            shp.append(0.1 * ((be - ow) - (en - bo)))
        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((PLAY_DIM,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            if rng.random() < eps:
                valid = [k for k in range(PLAY_DIM) if m0[k] == 0.0]
                a_type = rng.choice(valid)
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                tgs = _lt(game, p, cards[ci])
                bits = tuple(1 if j < min(len(tgs), 2) else 0
                             for j in range(3))
                sa.append((s, (ci, bits)))
                bo = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity != p.identity)
                be = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity == p.identity)
                try:
                    game.use_card(p, cards[ci], list(tgs[:2]),
                                  as_card=cards[ci])
                except Exception:
                    raise
                note(game, p, bo, be)
                return True
            a_type = int(torch.argmax(q[:PLAY_DIM] + m0).item())
            if a_type == 11 or a_type >= n_card:
                return False
            ci = a_type
            pick = cards[ci]
            tgs = _lt(game, p, pick)
            sel, bits = [], []
            for j in range(3):
                ro = float(q[PLAY_DIM + 3 * ci + j])
                v = 0.0
                if j == 0 and len(tgs) >= 1:
                    v = 1.0 if ro > 0 else 0.0
                elif j == 1 and len(tgs) >= 2:
                    v = 1.0 if ro > 0 else 0.0
                elif j == 2:
                    v = 1.0 if ro > 0 else 0.0
                bits.append(v)
                if v:
                    t = tgs[j] if j < len(tgs) else (p if j == 2 else None)
                    if t is not None:
                        sel.append(t)
            sa.append((s, (ci, tuple(int(b) for b in bits))))
            bo = sum(q2.hp for q2 in game.alive_players()
                     if q2.identity != p.identity)
            be = sum(q2.hp for q2 in game.alive_players()
                     if q2.identity == p.identity)
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            note(game, p, bo, be)
            return True
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        w_ = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner == 'fan'
                                             else 'undecided')
        games += 1
        if w_ == 'zhu':
            wins += 1
        r_f = 1.0 if w_ == 'zhu' else (-1.0 if w_ == 'fan' else 0.0)
        rs = list(shp)
        if rs:
            rs[-1] += r_f
        traj.append((sa, rs, r_f))
    lv_l, lp_l = [], []
    for sa_g, rs, r_f in traj:
        T = len(sa_g)
        if T == 0:
            continue
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        xs = torch.from_numpy(np.stack([s for s, _ in sa_g])).float()
        with torch.no_grad():
            V = net(xs, head='value')[:, 0]
        r_t = torch.tensor(rs, dtype=torch.float32)
        V_next = torch.cat([V[1:], torch.tensor([0.0])])
        done_mask = torch.zeros(T)
        done_mask[-1] = 1.0
        td_t = r_t + GAMMA * V_next * (1.0 - done_mask)
        lv = F.smooth_l1_loss(V, td_t)
        A = torch.tensor(Gv, dtype=torch.float32) - V
        if A.std() > 1e-6:
            A = (A - A.mean()) / (A.std() + 1e-8)
        log_pi = F.log_softmax(net(xs, head='policy')[:, :PLAY_DIM],
                               dim=-1)
        a_sel = torch.tensor([a[0] for _, a in sa_g], dtype=torch.long)
        log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        lp = -(w * A * log_pa).mean()
        lv_l.append(lv)
        lp_l.append(lp)
    lv = sum(lv_l) / max(1, len(lv_l))
    lp = sum(lp_l) / max(1, len(lp_l))
    opt.zero_grad()
    (lv + lp).backward()
    gn = math.sqrt(sum(p.grad.norm().item() ** 2
                       for p in net.parameters()
                       if p.grad is not None))
    w_before = {k: v.clone() for k, v in net.state_dict().items()}
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    num = den = 0.0
    for k in w_before:
        d = (w_before[k] - net.state_dict()[k]).norm().item()
        num += d * d
        den += w_before[k].norm().item() ** 2
    rel = math.sqrt(num / max(den, 1e-12)) * 100.0
    return wins, games, lv.item(), lp.item(), gn, rel


def policy_l2(net, ck):
    """策略头相对 BC451 权重 L2（验「不毁」）。"""
    _sd = torch.load(ck, map_location='cpu')['state_dict']
    cur = net.state_dict()
    num = 0.0
    den = 0.0
    for k in ('enc.0.weight', 'enc.0.bias', 'enc.2.weight', 'enc.2.bias'):
        d = (cur[k] - _sd[k]).float().norm().item()
        num += d * d
        den += cur[k].float().norm().item() ** 2
    dw = (cur['policy.weight'] - _sd['head.weight']).float().norm().item()
    db = (cur['policy.bias'] - _sd['head.bias']).float().norm().item()
    num += dw * dw + db * db
    den += cur['policy.weight'].float().norm().item() ** 2 + \
        cur['policy.bias'].float().norm().item() ** 2
    return math.sqrt(num / max(den, 1e-12)) * 100.0


def main_per_action_(net, bc_ref, seedbase):
    """同 p32：策略头 vs BC451 argmax 一致率。"""
    from p32_vd_awr import main_per_action as mpa
    return mpa(net, bc_ref, 'x', seedbase)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--awr', type=float, required=True)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    nm = f'w{int(args.awr)}_s{"1" if args.seedbase==20261127 else "2"}'
    cfg = {'script': SCRIPT_HASH, 'awr': args.awr,
           'seedbase': args.seedbase, 'epochs': EPOCHS, 'gpe': GPE,
           'lr': LR, 'gamma': GAMMA, 'eval_n': EVAL_N,
           'guard': {'pa': GUARD_PA, 'profile': GUARD_PROFILE},
           'judge': {'baseline': '≥BC451−5pt(47.3/53.3)',
                     'target': 'vs prior 57.3/59.7 配对CI下界>0'}}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p33] config hash={cfg_hash} awr={args.awr} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p33] 件0 未过 → 作废", flush=True)
        return
    ck = f'data_rl/p21bc451_seed{"1" if args.seedbase==20261127 else "2"}.pt'
    bcA = 52.3 if args.seedbase == 20261127 else 58.3
    prior_v = 57.3 if args.seedbase == 20261127 else 59.7
    net = NetVD(DIM451)
    _sd = torch.load(ck, map_location='cpu')['state_dict']
    sd2 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd2['policy.weight'] = _sd['head.weight']
    sd2['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd2, strict=False)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    bc_ref = NetVD(DIM451)
    bc_ref.load_state_dict(sd2, strict=False)
    rows = []
    guarded = None
    for ep in range(EPOCHS):
        w_, g_, lv, lp, gn, rel = one_epoch_awr(net, opt, args.seedbase,
                                                ep, args.awr)
        snap = f'data_rl/full_dqn_p33_{nm}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        pa = main_per_action_(net, bc_ref, args.seedbase)
        pf = profile_median(net, args.seedbase)
        l2 = policy_l2(net, ck)
        wa, wp = [], []
        for gi in range(EVAL_N):
            sd = args.seedbase * 1000 + gi
            wa.append(run_A_arm(net, sd))
            wp.append(run_prior_arm(sd))
        pt, ci = paired_ci(wa, wp, seed=8800 + args.seedbase % 1000)
        a_pct = 100.0 * sum(wa) / EVAL_N
        p_pct = 100.0 * sum(wp) / EVAL_N
        rows.append({'ep': ep + 1, 'train': 100.0 * w_ / g_,
                     'A': a_pct, 'prior': p_pct, 'pair_pt': pt,
                     'ci': ci, 'pa': pa, 'profile': pf, 'lp': lp,
                     'gn': gn, 'rel': rel, 'l2': l2})
        print(f"[p33:{nm}] ep{ep+1} train={100*w_/g_:.0f}% A={a_pct:.1f}% "
              f"prior={p_pct:.1f}% Δ={pt:+.1f}pt CI[{ci[0]:+.1f},"
              f"{ci[1]:+.1f}] pa={pa:.1f}% profile={pf:.2f} "
              f"lp={lp:+.3f} gn={gn:.2f} relΔw={rel:.2f}% "
              f"L2(策略头)={l2:.2f}%", flush=True)
        if pa < GUARD_PA or pf < GUARD_PROFILE:
            guarded = {'ep': ep + 1, 'pa': pa, 'profile': pf}
            print(f"[p33:{nm}] 护栏 ep{ep+1}: pa={pa:.1f}%<{GUARD_PA} "
                  f"或 profile={pf:.2f}<{GUARD_PROFILE} → 毁策略头、停",
                  flush=True)
            break
    best = max(rows, key=lambda r: r['A']) if rows else {}
    bl_ok = best.get('A', 0) >= bcA - 5.0
    tg_ok = best.get('ci', [0, 0])[0] > 0
    out = {'cfg': cfg_hash, 'awr': args.awr, 'seedbase': args.seedbase,
           'rows': rows, 'guard': guarded,
           'baseline_ok': bl_ok, 'target_ok': tg_ok,
           'best': best.get('A', None), 'bcA': bcA, 'prior': prior_v}
    with open(f'data_rl/p33_{nm}.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(out, ensure_ascii=False) + '\n')
    print(f"[p33:{nm} 判据] 保底(≥{bcA-5:.1f})={bl_ok} 目标(vs prior "
          f"{prior_v} CI下界>0)={tg_ok} bestA={best.get('A')} "
          f"guard={guarded}", flush=True)
    print(f"[绑定] {cfg_hash} 耗时{time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()