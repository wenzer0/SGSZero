# -*- coding: utf-8 -*-
"""P35 件A：AWR π 掩码修复（无条件，真正掩码版）2026-11-15 执行令。

修复：log_softmax(q[:12] + m0)，m0 与行为策略【同一实现】——行为侧在
sa 样本中记录每样本的候选掩码向量（11 候选 + 过 = 12 槽，合法=0、
非法=−1e9），AWR loss 用同一 m0 归一化 π。
5 代×25、双 seed、逐代五臂 N=300、逐代快照先落盘。
报 per-action 一致率（从 98–100% 降到 70–95%?）、profile、loss_p、
grad_norm、单步‖Δw‖/‖w‖。
判据：一致率降到 70–95% → 掩码原先在压制更新；仍 >98% → 掩码非瓶颈。
硬终止：件A 修掩码后一致率仍 >98% 且 件B 合并判未追平不成立 → 把关方
项目级结论。BC451 52.3/58.3% 保护。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p21_bc import train_eval
from p32_vd_awr import NetVD
from p33_awr import profile_median
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
EPOCHS = 5
LR = 1e-3
GAMMA = 0.9
EPS0 = 0.05
EVAL_N = 300


def per_action_agreement(net, bc_ref, seedbase, m=200):
    from p32_vd_awr import main_per_action as mpa
    return mpa(net, bc_ref, 'x', seedbase)


def eval_five(net, seedbase, n=EVAL_N):
    wins = 0
    for gi in range(n):
        seed = seedbase * 1000 + gi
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
        if g.winner == 'zhu':
            wins += 1
    return 100.0 * wins / n


def train_epoch(net, opt, seedbase, ep):
    eps = EPS0 * (1.0 - ep / (EPOCHS - 1))
    wins = games = 0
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
            n_card = len(cards)
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='policy')[0]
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
                sa.append((s, (ci, bits), m0.clone()))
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
            sa.append((s, (ci, tuple(int(b) for b in bits)), m0.clone()))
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
        rf = 1.0 if w_ == 'zhu' else (-1.0 if w_ == 'fan' else 0.0)
        rs = list(shp)
        if rs:
            rs[-1] += rf
        traj.append((sa, rs, rf))
    lv_l, lp_l = [], []
    for sa_g, rs, rf in traj:
        T = len(sa_g)
        if T == 0:
            continue
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        xs = torch.from_numpy(np.stack([s for s, _, _ in sa_g])).float()
        with torch.no_grad():
            V = net(xs, head='value')[:, 0]
        rt = torch.tensor(rs, dtype=torch.float32)
        Vn = torch.cat([V[1:], torch.tensor([0.0])])
        dm = torch.zeros(T)
        dm[-1] = 1.0
        td_t = rt + GAMMA * Vn * (1.0 - dm)
        lv = F.smooth_l1_loss(V, td_t)
        A = torch.tensor(Gv, dtype=torch.float32) - V
        if A.std() > 1e-6:
            A = (A - A.mean()) / (A.std() + 1e-8)
        # 【掩码修复】π 按每样本候选掩码归一化，与行为同一 m0
        qp = net(xs, head='policy')[:, :PLAY_DIM]
        m_batch = torch.stack([m0 for _, _, m0 in sa_g])[:, :PLAY_DIM]
        log_pi = F.log_softmax(qp + m_batch, dim=-1)
        a_sel = torch.tensor([a[0] for _, a, _ in sa_g], dtype=torch.long)
        log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        lp = -(A * log_pa).mean()
        lv_l.append(lv)
        lp_l.append(lp)
    lv = sum(lv_l) / max(1, len(lv_l))
    lp = sum(lp_l) / max(1, len(lp_l))
    opt.zero_grad()
    (lv + lp).backward()
    gn = math.sqrt(sum(p.grad.norm().item() ** 2
                       for p in net.parameters()
                       if p.grad is not None))
    wb = {k: v.clone() for k, v in net.state_dict().items()}
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    num = den = 0.0
    for k in wb:
        d = (wb[k] - net.state_dict()[k]).norm().item()
        num += d * d
        den += wb[k].norm().item() ** 2
    rel = math.sqrt(num / max(den, 1e-12)) * 100.0
    return wins, games, lv.item(), lp.item(), gn, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'epochs': EPOCHS, 'gpe': GPE, 'lr': LR,
           'gamma': GAMMA, 'eval_n': EVAL_N,
           'fix': 'AWR π 掩码: log_softmax(q[:12]+m0), m0与行为同实现',
           'judge': '一致率降到70–95% → 掩码在压制更新; 仍>98% → 非瓶颈'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p35a] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p35a] 件0 未过 → 作废", flush=True)
        return
    out = [f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓"]
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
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
        for ep in range(EPOCHS):
            w_, g_, lv, lp, gn, rel = train_epoch(net, opt, sdb, ep)
            snap = f'data_rl/full_dqn_p35a_{nm}.jsonl.ep{ep+1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()},
                       snap)
            pa = per_action_agreement(net, bc_ref, sdb)
            pf = profile_median(net, sdb)
            a5 = eval_five(net, sdb)
            out.append(f"[件A {nm} ep{ep+1}] 训练窗={100*w_/g_:.0f}% "
                       f"五臂A={a5:.1f}% 一致率={pa:.1f}% "
                       f"profile={pf:.2f} loss_p={lp:+.3f} "
                       f"gn={gn:.2f} 单步Δw={rel:.2f}%")
            print(f"[p35a {nm} ep{ep+1}] train={100*w_/g_:.0f}% "
                  f"A5={a5:.1f}% pa={pa:.1f}% pf={pf:.2f} "
                  f"gn={gn:.2f}", flush=True)
    out.append("[件A 判据] 掩码修复后一致率是否降到 70–95%? 见逐代 pa —— "
               "若 pa 仍全 ≥98% → 掩码非瓶颈（写读数、不结论）")
    text = "\n".join(out)
    with open('data_rl/p35a_mask.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()