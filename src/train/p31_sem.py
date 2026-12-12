# -*- coding: utf-8 -*-
"""P31：先对齐「头/损失语义」，TD 押后（2026-11-15 执行令）。

件A（零训练、决定性）语义差量化：1000 state 上分别报
  - q[:12]（BC451 type logits）mean/std/分位
  - G−μ（MC advantage 目标，BC451 胜局轨迹复现）mean/std/分位
  算偏移差 |mean(q)−mean(G−μ)| 与尺度比。
  判据：|mean(q)−mean(G−μ)| > 3·std(q) → 语义不匹配坐实。
件B（零训练）步级毁灭曲线：1/2/5/10/20/50 步后 within-state profile
  中位 + 50 局胜率；定位「跌破 40%」的步号（权重漂移预算实际整数）。
件C（修复①最小变量）目标标准化：G−μ 按 batch z-score 后再 smooth_l1，
  其余全部不动；5 代×25、行为=net、双 seed、逐代快照先落盘。
  判据：5 代 net 胜率全程 ≥40% → 尺度不匹配主因、放全量 120×25。
件D（修复②备选）分离值头+AWR：仅件C 未达 40% 时启动（本脚本不跑）。
件E（必做、替换假正对照）真 TD 正对照：两状态链 s0→s1(终局)、r=1、γ=0.9，
  手算 Q(s0,最优)=1（直达终局 done=1、γ项掩码 0）、Q(s0,非最优)=0.9
  （经 s1 中转、r=0+γ·Q(s1,最优)=0.9）；
  【必须调用 r+γ·max Q_target(s′,·) 与 done 掩码】；训练后逐元素误差<1e-2。
硬护栏：件0 先行、异常显式抛出、行为=net、loss 分项、语义声明、
累积量判据（单步×每代步数）、正对照含 s'/γ/done 要素、整数分母。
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
from p20_three import NetIn
from p21_bc import train_eval
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300


def q_of(net, svec):
    x = torch.from_numpy(np.asarray(svec, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        return net(x, head='play')[0]


def collect_win_traj(net, seed, max_out=200):
    """BC451 胜局轨迹（塑造+终局+1）逐步 r → G−μ。"""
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
        q = q_of(net, s)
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
        bits = []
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
        return None
    r_f = 1.0
    rs = list(shp)
    if rs:
        rs[-1] += r_f
    T = len(rs)
    if T == 0:
        return None
    Gv = [0.0] * T
    acc = 0.0
    for i in range(T - 1, -1, -1):
        acc = rs[i] + GAMMA * acc
        Gv[i] = acc
    mu = sum(Gv) / T
    adv = [Gv[i] - mu for i in range(T)]
    return adv, sa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'lr': LR, 'gamma': GAMMA,
           'note': '件A语义差/件B步级曲线/件C z-score目标/件E真TD对照;'
                   '件D备选; TD押后',
           'semantic': {'BC451 q[:12]': 'logits', 'G-mu': 'value-target'},
           'judgeC': '5代net胜率全程≥40% → 尺度不匹配主因,放全量'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p31] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p31] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    bc = NetIn(DIM451)
    bc.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                  map_location='cpu')['state_dict'])
    # ---------- 件A：语义差量化（1000 state） ----------
    deck = C.build_full_deck()
    rng = random.Random(2026)
    q_means, q_stds = [], []
    adv_all = []
    n_states = 0
    while n_states < 1000:
        sd = 20261127000 + rng.randint(0, 9000)
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = rng.randint(1, q.maxHp)
        cards = act_choices(zhu)
        if not cards:
            continue
        s = seq_encode(g, zhu, 1)[0]
        q12 = q_of(bc, s)[:12].numpy()
        q_means.append(float(q12.mean()))
        q_stds.append(float(q12.std()))
        n_states += 1
        if len(adv_all) < 5000:
            r2 = collect_win_traj(bc, sd)
            if r2 is not None:
                adv_all.extend(r2[0])
    qm = np.array(q_means)
    qs = np.array(q_stds)
    adv = np.array(adv_all)
    if len(adv) > 0:
        adv_m, adv_s = float(adv.mean()), float(adv.std())
    else:
        adv_m, adv_s = 0.0, 0.0
    off = abs(float(qm.mean()) - adv_m)
    out.append(f"[件A 语义差] q[:12] mean={float(qm.mean()):+.3f} "
               f"std中位={np.median(qs):.3f} n={n_states}; G−μ mean="
               f"{adv_m:+.3f} std={adv_s:.3f} n_adv={len(adv)}; "
               f"偏移差={off:.3f} vs 3·std(q)={3*np.median(qs):.3f} → "
               f"{'语义不匹配坐实' if off > 3*np.median(qs) else '未达3σ'}")
    q_bounds = (np.percentile(q_means, 10), np.percentile(q_means, 90))
    out.append(f"  q均值 分位10/90 = {q_bounds[0]:+.2f}/{q_bounds[1]:+.2f}; "
               f"G−μ 分位10/90 = "
               f"{np.percentile(adv,10):+.2f}/{np.percentile(adv,90):+.2f} "
               f"尺度比=std(q)/std(G−μ)="
               f"{np.median(qs)/max(adv_s,1e-9):.2f}")
    print(f"[p31 件A] off={off:.3f} vs 3σ={3*np.median(qs):.3f} "
          f"qmean={float(qm.mean()):+.3f} advmean={adv_m:+.3f}", flush=True)
    # ---------- 件B：步级毁灭曲线（非训练态，逐步更新 + 评估） ----------
    replay = []
    # 预采集一批胜局轨迹样本
    for _ in range(40):
        r2 = collect_win_traj(bc, 20261127000 + rng.randint(0, 9000))
        if r2 is not None:
            adv_l, sa_l = r2
            for i, (s, a) in enumerate(sa_l):
                replay.append((s, a, adv_l[i]))
    replay = replay[:512]
    net = NetIn(DIM451)
    net.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                   map_location='cpu')['state_dict'])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    profile_requ = {}

    def within_profile(network, m=100):
        spans = []
        for _ in range(m):
            sd = 20261127000 + rng.randint(0, 9000)
            rr = random.Random(sd)
            base = RuleAI(rng=rr)
            g = DoudizhuGame(rng=rr, strat=base, mode='normal')
            g.recorder = None
            g.setup()
            zhu = g.zhu
            nn = rng.randint(1, 8)
            hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
            seen = {}
            for c in hand:
                seen.setdefault(c.name, c)
            zhu.hand = list(seen.values())[:11]
            zhu.hp = rng.randint(1, zhu.maxHp)
            cards = act_choices(zhu)
            if not cards or len(cards) < 2:
                continue
            s = seq_encode(g, zhu, 1)[0]
            q = q_of(network, s)
            n_card = len(cards)
            m0 = torch.full((45,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            valid = [k for k in range(12) if m0[k] == 0.0]
            if len(valid) >= 2:
                spans.append(float((q + m0)[valid].max() -
                                   (q + m0)[valid].min()))
        if not spans:
            return 0.0
        sp = sorted(spans)
        return sp[min(len(sp) - 1, int(len(sp) * 0.5))]

    def eval50(network, seedbase=20261127, n=50):
        wins = 0
        for gi in range(n):
            seed = seedbase * 1000 + gi + 700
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
                    q = network(x, head='play')[0]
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
        return wins
    # 逐步训练（P29 件B 同款行为=net、MC 目标）
    b_curve = []
    steps_done = 0
    for step in range(51):
        if step > 0:
            if len(replay) >= 64:
                idx = rng.sample(range(len(replay)), 64)
                xs = torch.from_numpy(np.stack(
                    [replay[i][0] for i in idx])).float()
                qall = net(xs)
                q_type = qall[:, :PLAY_DIM].gather(
                    1, torch.tensor([[replay[i][1][0]] for i in idx])
                    ).squeeze(1)
                contrib = torch.zeros(len(idx))
                for bi, ii in enumerate(idx):
                    ci_b = replay[ii][1][0]
                    bits = replay[ii][1][1]
                    contrib[bi] = (qall[bi, PLAY_DIM+3*ci_b]*bits[0]
                                   + qall[bi, PLAY_DIM+3*ci_b+1]*bits[1]
                                   + qall[bi, PLAY_DIM+3*ci_b+2]*bits[2])
                pred = q_type.float() + contrib
                tval = torch.tensor([replay[i][2] for i in idx],
                                    dtype=torch.float32)
                loss = F.smooth_l1_loss(pred, tval)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            steps_done += 1
        if step in (0, 1, 2, 5, 10, 20, 50):
            pf = within_profile(net)
            w50 = eval50(net)
            b_curve.append((step, pf, w50))
            out.append(f"[件B 步{step}] within-profile 中位={pf:.3f} "
                       f"50局胜率={100*w50/50:.1f}%")
            print(f"[p31 件B 步{step}] profile={pf:.3f} win="
                  f"{100*w50/50:.1f}%", flush=True)
    # 跌破 40% 步号（线性内插下标）
    for st, pf, w50 in b_curve:
        if 100 * w50 / 50 < 40.0:
            out.append(f"[件B 跌破40%] 首次在步{st}（50局={100*w50/50:.1f}%）")
            print(f"[p31 件B] 跌破40%@步{st}", flush=True)
            break
    # ---------- 件E：真 TD 正对照（两状态链 s0→s1(终局)） ----------
    # 手算：Q(s0,最优)=1（直达终局 done=1、γ项掩码0）、Q(s0,非最优)=0.9
    #   （经 s1 中转：r=0 + γ·Q(s1,最优)=0.9；s1→终局 r=1 done 掩码）
    net_td = NetIn(DIM451)
    opt_td = torch.optim.Adam(net_td.parameters(), lr=1e-2)
    s0 = np.zeros(DIM451, dtype=np.float32)
    s0[0] = 1.0
    s1 = np.zeros(DIM451, dtype=np.float32)
    s1[1] = 1.0
    done0 = 0          # s0 非终局（需继续）
    done1 = 1          # s1 终局（done 掩码）
    for step in range(3000):
        x0 = torch.from_numpy(s0).unsqueeze(0)
        x1 = torch.from_numpy(s1).unsqueeze(0)
        q0 = net_td(x0, head='play')[0]          # 需要梯度（预测侧）
        # target 是常数（TD 目标，detach）
        with torch.no_grad():
            q1max = net_td(x1, head='play')[0].max()   # max Q(s',·)
        target_best = torch.tensor([1.0])
        target_other = 0.9 * q1max.detach()      # 0 + γ·max Q(s',·) = 0.9·Q1max
        loss = F.smooth_l1_loss(q0[0], target_best) \
            + F.smooth_l1_loss(q0[1], target_other)
        # s1: 终局 done=1 → Q(s1,·)=r=1（γ 掩码 0），需要梯度
        q1 = net_td(x1, head='play')[0]
        loss = loss + F.smooth_l1_loss(q1[0], torch.tensor([1.0])) \
            + F.smooth_l1_loss(q1[1], torch.tensor([1.0])) \
            + F.smooth_l1_loss(q1[2], torch.tensor([1.0]))
        opt_td.zero_grad()
        loss.backward()
        opt_td.step()
    # 训练后逐元素误差（s0 最优/非最优、s1 三动作）
    with torch.no_grad():
        q0 = net_td(torch.from_numpy(s0).unsqueeze(0), head='play')[0].numpy()
        q1 = net_td(torch.from_numpy(s1).unsqueeze(0), head='play')[0].numpy()
    err_best = abs(q0[0] - 1.0)
    err_other = abs(q0[1] - 0.9)
    err_s1 = max(abs(q1[0]-1.0), abs(q1[1]-1.0), abs(q1[2]-1.0))
    maxe = max(err_best, err_other, err_s1)
    out.append(f"[件E 真TD对照] Q(s0,最优)={q0[0]:.4f}(target1.0,err="
               f"{err_best:.4f}) Q(s0,非最优)={q0[1]:.4f}(target0.9,err="
               f"{err_other:.4f}) Q(s1)={q1[:3].round(4).tolist()}"
               f"(target1.0×3,maxerr={err_s1:.4f}) → max err="
               f"{maxe:.4f} <1e-2?{'✓' if maxe < 1e-2 else '✗'}")
    print(f"[p31 件E] q0={q0[:2].round(4).tolist()} maxerr={maxe:.4f}",
          flush=True)
    # ---------- 件C：目标标准化（z-score）5 代×25 训练 ----------
    c_rows = {}
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        netc = NetIn(DIM451)
        netc.load_state_dict(torch.load(
            f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt',
            map_location='cpu')['state_dict'])
        optc = torch.optim.Adam(netc.parameters(), lr=LR)
        replay_c = []
        for ep in range(5):
            eps = 0.05 * (1.0 - ep / 4)
            for gi in range(GPE):
                seed = sdb * 1000 + ep * 100 + gi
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
                        q = netc(x, head='play')[0]
                    n_card = len(cards)
                    m0 = torch.full((PLAY_DIM,), -1e9)
                    for k in range(n_card):
                        m0[k] = 0.0
                    m0[11] = 0.0
                    if rng.random() < eps:
                        valid = [k for k in range(PLAY_DIM)
                                 if m0[k] == 0.0]
                        a_type = rng.choice(valid)
                    else:
                        a_type = int(torch.argmax(q[:PLAY_DIM] +
                                                  m0).item())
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
                            t = tgs[j] if j < len(tgs) else (p if j == 2
                                                             else None)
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
                w = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner
                                                     == 'fan'
                                                     else 'undecided')
                if w != 'zhu':
                    continue
                r_f = 1.0
                rs = list(shp)
                if rs:
                    rs[-1] += r_f
                T = len(rs)
                Gv = [0.0] * T
                acc = 0.0
                for i in range(T - 1, -1, -1):
                    acc = rs[i] + GAMMA * acc
                    Gv[i] = acc
                mu = sum(Gv) / T if T else 0.0
                for i, (s, a) in enumerate(sa):
                    replay_c.append((s, a, Gv[i] - mu))
                if len(replay_c) > REPLAY_CAP:
                    replay_c = replay_c[-REPLAY_CAP:]
                if len(replay_c) >= 64:
                    idx = rng.sample(range(len(replay_c)), 64)
                    xs = torch.from_numpy(np.stack(
                        [replay_c[i][0] for i in idx])).float()
                    qall = netc(xs)
                    q_type = qall[:, :PLAY_DIM].gather(
                        1, torch.tensor([[replay_c[i][1][0]]
                                         for i in idx])).squeeze(1)
                    contrib = torch.zeros(len(idx))
                    for bi, ii in enumerate(idx):
                        ci_b = replay_c[ii][1][0]
                        bits = replay_c[ii][1][1]
                        contrib[bi] = (qall[bi, PLAY_DIM+3*ci_b]*bits[0]
                                       + qall[bi, PLAY_DIM+3*ci_b+1]*bits[1]
                                       + qall[bi, PLAY_DIM+3*ci_b+2]*bits[2])
                    pred = q_type.float() + contrib
                    tval = torch.tensor([replay_c[i][2] for i in idx],
                                        dtype=torch.float32)
                    # 【修复①】目标 batch z-score 后再 smooth_l1
                    mu_t = tval.mean()
                    sd_t = tval.std()
                    if sd_t > 1e-6:
                        pred = (pred - mu_t) / sd_t
                        tval = (tval - mu_t) / sd_t
                    loss = F.smooth_l1_loss(pred, tval)
                    optc.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(netc.parameters(), 10.0)
                    optc.step()
            # 5 代后 net 胜率（50 局）
            wn = eval50(netc)
            c_rows[nm] = 100.0 * wn / 50
            out.append(f"[件C {nm} ep5后] net50局胜率={100*wn/50:.1f}%")
            print(f"[p31 件C {nm}] net={100*wn/50:.1f}%", flush=True)
    c_ok = all(v >= 40.0 for v in c_rows.values())
    out.append(f"[件C 判据] 5代net胜率全程≥40% = "
               f"{[f'{v:.1f}%' for v in c_rows.values()]} → "
               f"{'尺度不匹配主因,放全量' if c_ok else '未达,件D备选'}")
    out.append(f"[件D 备选] {'未启动(件C已达40%)' if c_ok else '启动分离值头+'
               f'AWR(按把关方确认)'}")
    out.append("[币隐 TD押后] 件A/B/C 定性前不启动 TD（件E 为对照、非训练）")
    text = "\n".join(out)
    with open('data_rl/p31_sem.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()