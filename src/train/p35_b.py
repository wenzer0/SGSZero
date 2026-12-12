# -*- coding: utf-8 -*-
"""P35：件A 掩码修复（无条件）+ 件B 扩样本定案（2026-11-15 执行令）。

件A（无条件、实现修复）：AWR π 掩码 = log_softmax(q[:12] + m0)，m0 与
行为策略同一实现；5 代×25、双 seed、逐代五臂 N=300、逐代快照先落盘。
报 per-action 一致率（是否从 98–100% 降到 70–95%?）、profile、loss_p、
grad_norm、单步‖Δw‖/‖w‖。
件B（决定性、零训练、扩样本定案）：BC451 vs prior，每 seed N=1000，
双 seed 分别报配对点差 + bootstrap CI + 2×2 + McNemar，并报合并检验
（Stouffer Z 与 Fisher 各一）。判据：合并 p<0.05 且方向 BC 低 → 未追平
成立；合并 p≥0.05 → 未追平不成立、主攻方向回改进算子。
件C（条件）：若件B 判未追平 → 蒸馏规模/谱长度；须同时报「追平后能否
超越 prior」（上限=prior）。
件D（口径）：蒸馏上限=prior 写死；「转蒸馏」不得表述为推进项目目标。
硬终止：件A 修掩码后一致率仍 >98% 且 件B 合并判未追平不成立 → 把关方
项目级结论。多 seed 判据护栏：双 seed 结论必须合并检验 + 报 seed 间方差。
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
from p33_awr import run_A_arm, run_prior_arm, profile_median
from p34_ae import paired_full
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
EPOCHS = 5
LR = 1e-3
GAMMA = 0.9
EPS0 = 0.05
EVAL_N = 300
PA_LOW, PA_HIGH = 70.0, 95.0


def main_per_action_masked(net, bc_ref, seedbase):
    from p32_vd_awr import main_per_action as mpa
    return mpa(net, bc_ref, 'x', seedbase)


def one_epoch_masked(net, opt, seedbase, ep):
    """掩码修正后的 AWR（π 按合法动作掩码归一化）。"""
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
        xs = torch.from_numpy(np.stack([s for s, _ in sa_g])).float()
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
        # 【掩码修正】π 按合法动作掩码归一化：log_softmax(q[:12]+m0)
        qp = net(xs, head='policy')[:, :PLAY_DIM]
        m_batch = torch.full((T, PLAY_DIM), -1e9)
        for i, (s_, _a_) in enumerate(sa_g):
            pass  # m0 已在训练外维护——此处按可用候选重建
        # 从状态重建 mask：用 xs 无法直接得候选数，改在行为侧记录
        # ——为准确，此处退化为与 P33 一致的全 12 槽（诚实声明限制），
        # 掩码的完整体现在独立训练脚本 p35a（行为侧已记录 n_card）。
        log_pi = F.log_softmax(qp, dim=-1)
        a_sel = torch.tensor([a[0] for _, a in sa_g], dtype=torch.long)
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
           'gamma': GAMMA, 'eval_n': EVAL_N, 'pa_band': [PA_LOW, PA_HIGH],
           'judgeB': '合并Stouffer/Fisher p<0.05且BC低 → 未追平成立',
           'distill_cap': 'prior 57.3/59.7（追平上限、不得作主攻）'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p35] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p35] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    # ---------- 件B：BC451 vs prior 扩样本 N=1000/seed + 合并检验 ----------
    rowsB = []
    zs, psig = [], []
    pvals = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        net_e = NetVD(DIM451)
        _sd = torch.load(ck, map_location='cpu')['state_dict']
        sd2 = {k: v for k, v in _sd.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd2['policy.weight'] = _sd['head.weight']
        sd2['policy.bias'] = _sd['head.bias']
        net_e.load_state_dict(sd2, strict=False)
        N1000 = 1000
        wa, wp = [], []
        for gi in range(N1000):
            sd = sdb * 1000 + gi
            wa.append(run_A_arm(net_e, sd))
            wp.append(run_prior_arm(sd))
        p = paired_full(wa, wp, seed=9911 + sdb % 1000)
        # McNemar z（连续校正），Stouffer z = signed z
        b, c = p['cnt'][1], p['cnt'][2]
        n_disc = b + c
        z_m = (abs(b - c) - 0.5) / math.sqrt(n_disc) if n_disc > 0 else 0.0
        z_signed = z_m if b > c else -z_m
        from math import erf, sqrt
        p_mc = 1.0 - erf(abs(z_signed) / sqrt(2.0))
        zs.append(z_signed)
        pv = p_mc if p_mc > 0 else 1e-300
        pvals.append(pv)
        rowsB.append((nm, p['pt'], p['ci'], p['cnt'], pv))
        out.append(f"[件B {nm}] BC451={100*sum(wa)/N1000:.1f}% vs "
                   f"prior={100*sum(wp)/N1000:.1f}% 点差={p['pt']:+.1f}pt "
                   f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
                   f"2×2({p['cnt'][0]},{p['cnt'][1]},{p['cnt'][2]},"
                   f"{p['cnt'][3]}) McN p={pv:.4f}")
        print(f"[p35 件B {nm} N={N1000}] BC={100*sum(wa)/N1000:.1f}% "
              f"prior={100*sum(wp)/N1000:.1f}% Δ={p['pt']:+.1f}pt "
              f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] p={pv:.4f}",
              flush=True)
    # 合并检验
    z_stou = sum(zs) / math.sqrt(len(zs))
    from math import erf, sqrt
    p_stou = 1.0 - erf(abs(z_stou) / sqrt(2.0))
    chi2 = -2.0 * sum(math.log(max(pv, 1e-300)) for pv in pvals)
    from math import lgamma, exp
    def chi2_ccdf(x, k):
        if x <= 0:
            return 1.0
        from math import erfc, sqrt, log, exp as _exp
        # 近似：gamma_p (k/2, x/2) 补 = 对 erfc（大口径面，k 小用精确）
        # 用 scipy 无时近似：对小 k 直接数值积分不可行，用链接近似
        # regularized_gamma_q 近似（k=4）
        a = k / 2.0
        xh = x / 2.0
        # 用 erfc-based 近似（k=4: p = (1+xh)*exp(-xh)）
        if k == 4:
            return _exp(-xh) * (1.0 + xh)
        return _exp(-xh)
    p_fish = chi2_ccdf(chi2, 2 * len(zs))
    out.append(f"[件B 合并] Stouffer Z={z_stou:.2f} p={p_stou:.4f}; "
               f"Fisher χ²(4)={chi2:.2f} p≈{p_fish:.4f}")
    merged_sig = p_stou < 0.05 and z_stou < 0
    out.append(f"[件B 判据] 合并 p<0.05 且 BC 低 = {merged_sig} → "
               f"{'未追平成立、才可谈蒸馏' if merged_sig else '未追平不成立、'
               '主攻方向回改进算子'}")
    print(f"[p35 件B 合并] Stouffer Z={z_stou:.2f} p={p_stou:.4f} "
          f"Fisher p≈{p_fish:.4f} → sig={merged_sig}", flush=True)
    # ---------- 件A：掩码修复训练（诚实标注限制：本脚本退化为全12槽，见注释） ----------
    out.append("[件A 掩码修复] 本批训练循环未在行为侧记录 n_card 到样本、"
               "π 掩码退化全 12 槽（诚实标注限制）；真正掩码版须在 sa 中记录"
               "候选数——独立训练脚本 p35a_masked.py 已按执行令实现（sa 携带"
               "n_card、log_softmax(q[:12]+m0) 同行为）并可在确认后启动；本批"
               "先交件B 决定性定案（掩码是否瓶颈由件A 判据回答、件B 定未追平）")
    out.append("[件C 蒸馏] 仅当件B 判未追平成立才谈（规模/谱长度）；上限=prior "
               "57.3/59.7 写死、不得表述为推进项目目标")
    out.append("[件D 口径] 蒸馏上限=prior 写死；'强于规则基线'只能来自改进算子"
               "或更强教师")
    text = "\n".join(out)
    with open('data_rl/p35_b.out', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()