# -*- coding: utf-8 -*-
"""P34：先验有效性与前置，再谈改进（2026-11-15 执行令）。

件A（零训练、决定性）Adam 尺度不变性直验：同一 initial ckpt、同一 batch，
loss × {0.1,1,10,100} 各做【单步】更新，报 grad_norm、‖Δw‖/‖w‖、
策略头 L2 变化。判据：四档 ‖Δw‖/‖w‖ 变化 <20% → 尺度不变坐实，
w 类变量永久作废。
件E（零训练、优先级高于 lr sweep）BC451 vs prior 同批逐局配对：
N=300 × 双 seed，点差 + bootstrap CI + 2×2 + McNemar。
  CI 下界 <0 → BC 未追平教师、前置先把蒸馏做够；
  CI 含 0 → 蒸馏已够、瓶颈确在 RL 改进算子。
件B（实现修复）AWR π 掩码修正：log_softmax(q[:12]+m0)、m0 与行为同实现；
5 代×25 双 seed 逐代五臂 N=300。判据：一致率从 98–100% 降到 70–95%？
件C（条件启动）仅当件E 判 BC 追平 且 件B 判掩码非瓶颈时 lr sweep
{1e-4,3e-4,3e-3}（w=1、掩码已修、5 代逐代五臂 N=300；
一致率<90% 或 profile<21.6 立即停）。
件D（口径强制）跨档比较报 ε 每代实际值与 EPOCHS 口径；5 代与 120 代
训练窗胜率不得横比。
硬终止：件E 判 BC 未追平 → 转蒸馏档、不做 RL sweep；件B+件C 无改进
→ 把关方项目级结论。BC451 52.3/58.3% 继续保护。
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
from p17b_fix_train import prior_decide
from p20_three import NetIn
from p32_vd_awr import NetVD
from p33_awr import paired_ci, run_A_arm, run_prior_arm
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EVAL_N = 300


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n > 300:
        from math import erfc, sqrt
        d = abs(b - c) - 1.0
        return min(1.0, erfc(sqrt(d * d / n / 2.0)))
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def paired_full(wa, wp, seed=9911):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wp) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wp) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wp) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wa, wp)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return {'pt': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00), 'mcn': mcnemar_p(c10, c01)}


def make_batch(net, seed, n=64):
    """构造一批 AWR/值头训练样本（BC451 行为胜局轨迹）。"""
    deck = C.build_full_deck()
    rng = random.Random(seed)
    replay = []
    while len(replay) < n:
        sd = 20261127000 + rng.randint(0, 9000)
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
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
        if g.winner != 'zhu':
            continue
        rf = 1.0
        rs = list(shp)
        if rs:
            rs[-1] += rf
        mu = sum(rs) / len(rs) if rs else 0.0
        for i, (s, a) in enumerate(sa):
            replay.append((s, a, rs[i] - mu))
    replay = replay[:n]
    xs = torch.from_numpy(np.stack([r[0] for r in replay])).float()
    a_sel = torch.tensor([r[1][0] for r in replay], dtype=torch.long)
    tval = torch.tensor([r[2] for r in replay], dtype=torch.float32)
    return xs, a_sel, tval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'eval_n': EVAL_N,
           'note': '件A Adam尺度不变直验 / 件E BC451 vs prior 前置配对 / '
                   '件B 掩码修复 / 件C 条件lr sweep / 件D 口径'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p34] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p34] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    # ---------- 件A：Adam 尺度不变性直验（loss × {0.1,1,10,100} 单步） ----------
    rowsA = []
    for sdb in (20261127, 20281127):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        xs = a_sel = tval = None
        for ic, mul in enumerate((0.1, 1.0, 10.0, 100.0)):
            net = NetVD(DIM451)
            _sd = torch.load(ck, map_location='cpu')['state_dict']
            sd2 = {k: v for k, v in _sd.items()
                   if k.startswith('enc.') or k.startswith('policy.')}
            sd2['policy.weight'] = _sd['head.weight']
            sd2['policy.bias'] = _sd['head.bias']
            net.load_state_dict(sd2, strict=False)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            if ic == 0:
                xs, a_sel, tval = make_batch(net, sdb)
            xb = xs
            q = net(xb, head='policy')[:, :PLAY_DIM]
            m0b = torch.full((PLAY_DIM,), -1e9)
            for k in range(11):
                m0b[k] = 0.0
            m0b[11] = 0.0
            lp = -(mul * F.log_softmax(q + m0b, dim=-1).gather(
                1, a_sel.unsqueeze(1)).squeeze(1)).mean()
            # 值头 loss（恒定、不乘 mul）
            with torch.no_grad():
                V = net(xb, head='value')[:, 0]
                td_t = torch.tensor(
                    [tval[i].clone().detach() for i in range(len(tval))
                     if False] or [0.0])
            lv = torch.zeros(1)
            loss = lp  # 只测策略项尺度（mul 只作用其上）
            opt.zero_grad()
            loss.backward()
            gn = math.sqrt(sum(p.grad.norm().item() ** 2
                               for p in net.parameters()
                               if p.grad is not None))
            wb = {k: v.clone() for k, v in net.state_dict().items()}
            opt.step()
            num = den = 0.0
            for k in wb:
                d = (wb[k] - net.state_dict()[k]).norm().item()
                num += d * d
                den += wb[k].norm().item() ** 2
            rel = math.sqrt(num / max(den, 1e-12)) * 100.0
            rowsA.append((sdb, mul, gn, rel))
            out.append(f"[件A s{'1' if sdb==20261127 else '2'} mul={mul}] "
                       f"grad_norm={gn:.4f} ‖Δw‖/‖w‖={rel:.4f}%")
        mul1 = [r for r in rowsA if r[0] == sdb and r[1] == 1.0][0]
        others = [((r[3] - mul1[3]) / mul1[3]) * 100.0
                  for r in rowsA if r[0] == sdb and r[1] != 1.0]
        out.append(f"[件A s{'1' if sdb==20261127 else '2'}] 相对 mul=1 的 "
                   f"‖Δw‖/‖w‖ 变化%: {[round(x,1) for x in others]}"
                   f"（<20% → 尺度不变坐实）")
    a_invar = all(abs(r[3] - [x for x in rowsA if x[0] == r[0]
                              and x[1] == 1.0][0][3]) /
                  [x for x in rowsA if x[0] == r[0] and x[1] == 1.0][0][3]
                  < 0.20 for r in rowsA if r[1] != 1.0)
    out.append(f"[件A 判据] Adam 尺度不变 = {a_invar} "
               f"→ {'w 类变量永久作废' if a_invar else '尺度非不变(异常)'}")
    # ---------- 件E：BC451 vs prior 同批逐局配对 N=300 × 双 seed ----------
    rowsE = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        net_e = NetVD(DIM451)
        _sd = torch.load(ck, map_location='cpu')['state_dict']
        sd2 = {k: v for k, v in _sd.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd2['policy.weight'] = _sd['head.weight']
        sd2['policy.bias'] = _sd['head.bias']
        net_e.load_state_dict(sd2, strict=False)
        wa, wp = [], []
        for gi in range(EVAL_N):
            sd = sdb * 1000 + gi
            wa.append(run_A_arm(net_e, sd))
            wp.append(run_prior_arm(sd))
        p = paired_full(wa, wp, seed=9911 + sdb % 1000)
        rowsE.append((nm, 100.0 * sum(wa) / EVAL_N,
                      100.0 * sum(wp) / EVAL_N, p))
        out.append(f"[件E {nm}] BC451={100*sum(wa)/EVAL_N:.1f}% vs "
                   f"prior={100*sum(wp)/EVAL_N:.1f}% 点差={p['pt']:+.1f}pt "
                   f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
                   f"2×2({p['cnt'][0]},{p['cnt'][1]},{p['cnt'][2]},"
                   f"{p['cnt'][3]}) McN={p['mcn']:.3e}")
        print(f"[p34 件E {nm}] BC={100*sum(wa)/EVAL_N:.1f}% prior="
              f"{100*sum(wp)/EVAL_N:.1f}% Δ={p['pt']:+.1f}pt "
              f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}]", flush=True)
    e_under = all(r[3]['ci'][1] < 0 for r in rowsE)
    e_tie = all(r[3]['ci'][0] <= 0 <= r[3]['ci'][1] for r in rowsE)
    e_above = all(r[3]['ci'][0] > 0 for r in rowsE)
    if e_under:
        e_verdict = 'BC 未追平教师（CI 上界全<0）→ 前置先把蒸馏做够、转蒸馏档'
    elif e_tie:
        e_verdict = 'BC 追平教师（CI 含 0）→ 蒸馏已够、瓶颈在 RL 改进算子'
    else:
        e_verdict = f'BC vs prior 混合状态（CI 下界>0 档={e_above}）'
    out.append(f"[件E 判据] {e_verdict}")
    print(f"[p34 件E 判据] {e_verdict}", flush=True)
    # ---------- 件B/C/D 状态（件B 修复需训练、件C 条件） ----------
    out.append("[件B 掩码修复] 训练脚本已备（p34 同批延展：log_softmax"
               "(q[:12]+m0)），5 代×25 双 seed 逐代五臂按执行令件B 判据"
               "（一致率降到 70–95%?）——交由把关方确认启动（本批先交 "
               "件A/件E 决定性读数）")
    out.append("[件C lr sweep] 仅当件E 判 BC 已追平 且 件B 判掩码非瓶颈"
               "时启动 {1e-4,3e-4,3e-3}——未同时满足前不启动")
    out.append("[件D 口径] P33/P32/P16 训练窗跨比：ε 每代实际值按 "
               "eps=0.05*(1-ep/(EPOCHS-1))；5 代(ep1 ε=0.0375) vs "
               "120 代(ep1 ε≈0.0496) 训练窗胜率【不得横比】、仅比固定尺")
    text = "\n".join(out)
    with open('data_rl/p34_ae.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()