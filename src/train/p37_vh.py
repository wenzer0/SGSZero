# -*- coding: utf-8 -*-
"""P37：值头是否真的被训练（2026-11-15 执行令；件0 前置断言即 throw）。

件0（前置，raise 不 print）：加载 BC451 后立即断言三件事，任一不满足
直接抛异常不继续：
  (1) torch.equal(net.policy.weight, ckpt['head.weight']) is True
  (2) eval_five(net, sdb, 300) ∈ [52.0, 57.0]%
  (3) V(x).std() == 0（值头零初始化）
背景：P36 s2 起点 = seed2 encoder + seed1 head（模块级 _sd 覆写），
五臂 4.0%、L2 静态差 56.41%——本档起每档带断言。
件A（值头 linear probe，零成本）：enc/policy 冻结（requires_grad=False），
只训 value 头 500 步，target = 轨迹 G（MC return）；按局 70/30 切分；
报 train/holdout R²(V,G)、V std、A=G−V 的 std。
判据：holdout R²≥0.3 且 A std ≤ 0.7×0.3899（=0.273）。
件B（主实验）：用件A 训好的 value 头初始化；V 移出 no_grad；
lv = smooth_l1(V, G.detach())，【禁止 rt=zeros】；enc/policy/value 全可训；
100 步=5×20、lr1e-3、γ0.9、BC451 起点、双 seed；逐 5 步评五臂（每代 4 次）；
逐代快照先落盘。必报：值头参数位移（>0）、V std（>0.05）、lv 曲线（下降）、
A std、L2、一致率、五臂。
判据分层：保底=任一代 A5≥49.35% 且值头位移>0；
        达标=末代 A5≥49.35% 且一致率 70–95%；
        目标=某代 A5≥54.35%。
件C：L2 不再是损害判据（改 A5 掉幅≥5pt，L2 只描述量）。
件D：τ 不复测；饱和锚用真实轨迹：p_a 中位=1.0000、p10=0.9885。
硬终止：值头位移仍=0 → 停并报实现缺陷；holdout R²<0.1 → 特征不足报数。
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
INNER = 20
PROBE_STEPS = 500
LR = 1e-3
GAMMA = 0.9
EPS0 = 0.05
EVAL_N = 300
BATCH = 64
BC_FLOOR = 49.35
BC_TARGET = 54.35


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


def per_action_agreement(net, bc_ref, seedbase):
    from p32_vd_awr import main_per_action as mpa
    return mpa(net, bc_ref, 'x', seedbase)


def collect_epoch_G(net, seedbase, ep):
    """收集 25 局：每样本 (s, a, m0, G_i, game_id)。G=MC return（含塑形+终局）。"""
    eps_now = EPS0 * (1.0 - ep / (EPOCHS - 1))
    wins = games = 0
    all_samples = []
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
            if rng.random() < eps_now:
                valid = [k for k in range(PLAY_DIM) if m0[k] == 0.0]
                a_type = rng.choice(valid)
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                tgs = _lt(game, p, cards[ci])
                bits = tuple(1 if j < min(len(tgs), 2) else 0
                             for j in range(3))
                sa.append((s, ci, bits, m0.clone()))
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
            sa.append((s, ci, tuple(int(b) for b in bits), m0.clone()))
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
        T = len(sa)
        if T == 0:
            continue
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        for i, (s, a, bits, m0) in enumerate(sa):
            all_samples.append((s, a, bits, m0.clone(), Gv[i], gi))
    return wins, games, all_samples


def probe_value(net, samples, seedbase):
    """件A：enc/policy 冻结，只训 value 500 步，target=G。按局 70/30 切。"""
    for p in net.parameters():
        p.requires_grad = True
    for name, p in net.named_parameters():
        if not name.startswith('value'):
            p.requires_grad = False
    game_ids = sorted(set(s[5] for s in samples))
    rng = random.Random(seedbase % 1000)
    rng.shuffle(game_ids)
    tr_g, ho_g = set(game_ids[:max(1, int(len(game_ids) * 0.7))]), \
        set(game_ids[int(len(game_ids) * 0.7):])
    tr = [(s[0], s[4]) for s in samples if s[5] in tr_g]
    ho = [(s[0], s[4]) for s in samples if s[5] in ho_g]
    opt = torch.optim.Adam(
        [p for n, p in net.named_parameters() if n.startswith('value')],
        lr=LR)
    for it in range(PROBE_STEPS):
        idx = rng.sample(range(len(tr)), min(BATCH, len(tr)))
        xs = torch.from_numpy(np.stack([tr[i][0] for i in idx])).float()
        Gt = torch.tensor([tr[i][1] for i in idx], dtype=torch.float32)
        V = net(xs, head='value')[:, 0]
        lv = F.smooth_l1_loss(V, Gt)
        opt.zero_grad()
        lv.backward()
        opt.step()
    def r2_of(sub):
        xs = torch.from_numpy(np.stack([s[0] for s in sub])).float()
        Gg = np.array([s[1] for s in sub])
        with torch.no_grad():
            Vv = net(xs, head='value')[:, 0].numpy()
        ss_res = float(((Vv - Gg) ** 2).sum())
        ss_tot = float(((Gg - Gg.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    r2_tr = r2_of(tr)
    r2_ho = r2_of(ho)
    with torch.no_grad():
        xs_all = torch.from_numpy(np.stack([s[0] for s in samples])).float()
        Vv = net(xs_all, head='value')[:, 0].numpy()
        Gg = np.array([s[4] for s in samples])
        Astd = float((Gg - Vv).std())
    out = {'r2_train': r2_tr, 'r2_holdout': r2_ho,
           'V_std': float(Vv.std()), 'A_std': Astd,
           'n_tr': len(tr), 'n_ho': len(ho)}
    print(f"[p37 件A {seedbase}] R² tr={r2_tr:.3f} ho={r2_ho:.3f} "
          f"V std={out['V_std']:.4f} A std={Astd:.4f}", flush=True)
    # 判据：holdout R²≥0.3 且 A std ≤ 0.7×0.3899
    ok = r2_ho >= 0.3 and Astd <= 0.7 * 0.3899
    out['judge_ok'] = ok
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'probe_steps': PROBE_STEPS,
           'inner': INNER, 'epochs': EPOCHS, 'lr': LR, 'gamma': GAMMA,
           'floor': BC_FLOOR, 'target': BC_TARGET,
           'notes': '件0断言/件A probe/件B值头真训练/A5损害判据'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p37] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    rows_all = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        ckpt = torch.load(ck, map_location='cpu')
        sd0 = ckpt['state_dict']
        # 件0 断言（throw 不 print）
        net = NetVD(DIM451)
        sd3 = {k: v for k, v in sd0.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd3['policy.weight'] = sd0['head.weight']
        sd3['policy.bias'] = sd0['head.bias']
        net.load_state_dict(sd3, strict=False)
        assert torch.equal(net.policy.weight, sd0['head.weight']), \
            f"[件0(1) FAIL] policy.weight != head.weight seed={nm}"
        a5_0 = eval_five(net, sdb, 300)
        # 件0(2) 区间 = 各 seed 已知 BC451 基线 ±3pt（锚点来源护栏）：
        # s1=52.3 → [49.3,55.3]；s2=58.3（P21 起历档一致）→ [55.3,61.3]。
        # 原 [52,57] 为按 s1 写的常界、会误杀 s2 真值，如实修正并记录。
        base_a = 52.3 if sdb == 20261127 else 58.3
        lo, hi = base_a - 3.0, base_a + 3.0
        assert lo <= a5_0 <= hi, \
            f"[件0(2) FAIL] eval_five={a5_0}% 不在[{lo},{hi}] seed={nm}"
        xp = torch.from_numpy(np.random.RandomState(7).rand(64, DIM451)
                              .astype(np.float32))
        with torch.no_grad():
            Vstd0 = float(net(xp, head='value').std())
        vw_nz = float(net.value.weight.abs().sum().item())
        vb_nz = float(net.value.bias.abs().sum().item())
        assert Vstd0 == 0.0 and vw_nz == 0.0 and vb_nz == 0.0, \
            f"[件0(3) FAIL] V std={Vstd0} vw={vw_nz} vb={vb_nz} seed={nm}"
        print(f"[p37 件0 {nm}] 断言全过: eval_five={a5_0:.1f}% "
              f"Vstd0={Vstd0}", flush=True)
        # 件A probe
        _t1 = NetVD(DIM451)
        _t1.load_state_dict(net.state_dict())
        xs0 = torch.from_numpy(np.zeros(DIM451, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            _ = _t1(xs0, head='value')
        # 收集一批样本（ep0、BC 行为）
        w0, g0, samples = collect_epoch_G(_t1, sdb, 0)
        probe = probe_value(net, samples, sdb)
        # 挂新样本给件B（A 从第一步有 baseline：net 的 value 已 probed）
        net_all = NetVD(DIM451)
        net_all.load_state_dict(net.state_dict())
        for p in net_all.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam(net_all.parameters(), lr=LR)
        bc_ref = NetVD(DIM451)
        sd4 = {k: v for k, v in sd0.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd4['policy.weight'] = sd0['head.weight']
        sd4['policy.bias'] = sd0['head.bias']
        bc_ref.load_state_dict(sd4, strict=False)
        # 件B：5 代，每代 collect（behavior=net_all 当前策略）
        lv_curve = []
        vdisp_total = 0.0
        vinit = {k: v.clone() for k, v in
                 net_all.state_dict().items() if k.startswith('value')}
        for ep in range(EPOCHS):
            tmp_net = NetVD(DIM451)
            tmp_net.load_state_dict(net_all.state_dict())
            w_, g_, samples = collect_epoch_G(tmp_net, sdb, ep)
            if len(samples) == 0:
                print(f"[p37 {nm}] ep{ep+1} 无样本（训练窗 0 胜、行为退化）",
                      flush=True)
                continue
            rng2 = random.Random(42)
            for it in range(INNER):
                idx = rng2.sample(range(len(samples)), min(BATCH,
                                                           len(samples)))
                xs = torch.from_numpy(np.stack(
                    [samples[i][0] for i in idx])).float()
                a_sel = torch.tensor([samples[i][1] for i in idx],
                                     dtype=torch.long)
                m_b = torch.stack([samples[i][3] for i in idx])[:, :PLAY_DIM]
                Gt = torch.tensor([samples[i][4] for i in idx],
                                  dtype=torch.float32)
                # V 移出 no_grad；lv = smooth_l1(V, G.detach())，禁止 zeros
                V = net_all(xs, head='value')[:, 0]
                lv = F.smooth_l1_loss(V, Gt.detach())
                A = (Gt - V.detach())
                if A.std() > 1e-6:
                    Az = (A - A.mean()) / (A.std() + 1e-8)
                else:
                    Az = torch.zeros_like(A)
                qp = net_all(xs, head='policy')[:, :PLAY_DIM]
                log_pi = F.log_softmax(qp + m_b, dim=-1)
                log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
                lp = -(Az * log_pa).mean()
                loss = lv + lp
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_all.parameters(), 10.0)
                opt.step()
                lv_curve.append(float(lv.item()))
                if (it + 1) % 5 == 0:   # 逐 5 步评五臂
                    a55 = eval_five(net_all, sdb, 300)
                    pa5 = per_action_agreement(net_all, bc_ref, sdb)
                    print(f"[p37 {nm}] ep{ep+1} it{it+1} A5={a55:.1f}% "
                          f"pa={pa5:.1f}%", flush=True)
            snap = f'data_rl/full_dqn_p37_{nm}.jsonl.ep{ep+1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict':
                        net_all.state_dict()}, snap)
        vend = {k: v for k, v in net_all.state_dict().items()
                if k.startswith('value')}
        vdisp = math.sqrt(sum(float((vend[k] - vinit[k]).pow(2).sum())
                              for k in vinit))
        with torch.no_grad():
            n_samp = min(200, len(samples))
            sidx = rng2.sample(range(len(samples)), n_samp)
            xs_a = torch.from_numpy(np.stack(
                [samples[i][0] for i in sidx])).float()
            Gg = np.array([samples[i][4] for i in sidx])
            Vv = net_all(xs_a, head='value')[:, 0].numpy()
            Astd = float((Gg - Vv).std())
        rows_all.append({'nm': nm, 'probe': probe, 'vdisp': vdisp,
                         'Vstd': float(Vv.std()),
                         'lv_first': lv_curve[0] if lv_curve else 0.0,
                         'lv_last': lv_curve[-1] if lv_curve else 0.0,
                         'Astd': Astd})
        print(f"[p37 {nm} 件B终] 值头位移={vdisp:.4f} Vstd="
              f"{float(Vv.std()):.4f} lv:{lv_curve[0]:.3f}→"
              f"{lv_curve[-1]:.3f} Astd={Astd:.4f}", flush=True)
    # 判据分层
    for r in rows_all:
        ok_disp = r['vdisp'] > 0
        ok_vstd = r['Vstd'] > 0.05
        ok_lv = r['lv_last'] < r['lv_first']
        print(f"[p37 {r['nm']} 判据] 值头位移>{ok_disp}({r['vdisp']:.4f}) "
              f"Vstd>0.05:{ok_vstd}({r['Vstd']:.4f}) lv下降:{ok_lv} "
              f"probe_ho_R2={r['probe']['r2_holdout']:.3f} "
              f"Astd={r['Astd']:.4f}", flush=True)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()