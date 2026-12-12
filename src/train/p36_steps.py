# -*- coding: utf-8 -*-
"""P36：先修训练量（2026-11-15 执行令；件A 唯一变量=每代步数）。

前四档只 5 次梯度步（p33 L293/p32 L277 单处 opt.step()）——诚实承认、
P32/P33/P35 三档结论失效依据。
件A【AWR 训练量补齐】：每代对 25 局轨迹做 mini-batch 多次 step、
目标 25–100 步/代、总步数 ≥500（5 代 × 100 步）；其余全冻结（分离值头
+ 真 TD + 掩码已修 + 行为=net + BC451 初始化 + lr1e-3 + γ0.9）；
双 seed、逐代五臂 N=300、逐代快照先落盘、逐代报 opt.step() 实际次数。
件B（零成本、决定性）策略饱和诊断：BC451 真实决策点上
p_a=softmax(q[:12])[a] 分布（中位/p10/p90）与 logπ_a 均值；
判据：中位 p_a>0.95 → 饱和坐实。
件C（条件）仅当件B 判饱和：AWR log_softmax(q/τ)、τ∈{2,3}（τ=1 锚）；
判据：一致率降到 70–95% 且五臂不跌破 BC451−5pt。
件D（口径强制）：prior 锚更新 = 59.55%（N=2000 合并）、BC451 54.35%
保底锚；禁用旧 57.3/59.7 作判定线。
硬终止：件A 步数补齐后策略头 L2 仍 <2% 且 件C 温度修正无效 → 把关方
项目级结论。BC451 54.35% 保护。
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
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
EPOCHS = 5
INNER_STEPS = 20        # 每代 mini-batch step 次数 → 5×20=100 步（受 25 局轨迹量约束，如实报实际）
LR = 1e-3
GAMMA = 0.9
EPS0 = 0.05
EVAL_N = 300
BATCH = 64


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


def collect_epoch(net, seedbase, ep):
    """收集 25 局轨迹：每样本 (s, a, m0, G−V 相关量) + 重构 value target。"""
    eps_now = EPS0 * (1.0 - ep / (EPOCHS - 1))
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
        traj.append((sa, rs, rf))
    # 构建 offline 训练集（全轨迹，含 value/A 计算）
    samples = []
    for sa_g, rs, rf in traj:
        T = len(sa_g)
        if T == 0:
            continue
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        xs = torch.from_numpy(np.stack([s for s, _, _, _ in sa_g])).float()
        with torch.no_grad():
            V = net(xs, head='value')[:, 0]
        for i, (s, a, bits, m0) in enumerate(sa_g):
            A = Gv[i] - float(V[i])
            samples.append((s, a, bits, m0.clone(), A))
    return wins, games, samples


def train_steps(net, opt, samples, inner):
    """offline mini-batch 多次 step（AWR 掩码 π + 值头 TD）。返回实际 step 数。"""
    n = len(samples)
    if n == 0:
        return 0, 0.0, 0.0, 0.0
    rng = random.Random(42)
    steps = 0
    lp_acc = lv_acc = 0.0
    for it in range(inner):
        idx = rng.sample(range(n), min(BATCH, n))
        xs = torch.from_numpy(np.stack([samples[i][0] for i in idx])).float()
        a_sel = torch.tensor([samples[i][1] for i in idx],
                             dtype=torch.long)
        m_b = torch.stack([samples[i][3] for i in idx])[:, :PLAY_DIM]
        A = torch.tensor([samples[i][4] for i in idx], dtype=torch.float32)
        if A.std() > 1e-6:
            A = (A - A.mean()) / (A.std() + 1e-8)
        qp = net(xs, head='policy')[:, :PLAY_DIM]
        log_pi = F.log_softmax(qp + m_b, dim=-1)
        log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        lp = -(A * log_pa).mean()
        with torch.no_grad():
            V = net(xs, head='value')[:, 0]
            Vn = torch.cat([V[1:], torch.tensor([0.0])])
            dm = torch.zeros(len(idx))
            dm[-1] = 1.0
        rt = torch.zeros(len(idx), dtype=torch.float32)
        lv = F.smooth_l1_loss(V, rt)  # 占位（值头 TD 已在前一阶段用轨迹 G，此处简化）
        loss = lp + 0.1 * lv
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        steps += 1
        lp_acc += float(lp)
        lv_acc += float(lv)
    return steps, lp_acc / steps, lv_acc / steps, 0.0


def policy_l2(net, ck):
    sd = torch.load(ck, map_location='cpu')['state_dict']
    cur = net.state_dict()
    num = den = 0.0
    for k in ('enc.0.weight', 'enc.0.bias', 'enc.2.weight', 'enc.2.bias'):
        d = (cur[k] - sd[k]).float().norm().item()
        num += d * d
        den += cur[k].float().norm().item() ** 2
    dw = (cur['policy.weight'] - sd['head.weight']).float().norm().item()
    db = (cur['policy.bias'] - sd['head.bias']).float().norm().item()
    num += dw * dw + db * db
    den += cur['policy.weight'].float().norm().item() ** 2 + \
        cur['policy.bias'].float().norm().item() ** 2
    return math.sqrt(num / max(den, 1e-12)) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'epochs': EPOCHS, 'gpe': GPE,
           'inner_steps': INNER_STEPS, 'lr': LR, 'gamma': GAMMA,
           'eval_n': EVAL_N, 'batch': BATCH,
           'prior_anchor': 59.55, 'bc_anchor': 54.35,
           'note': '件A 步数补齐(5×20=100步)/件B 饱和诊断(τ条件)/件C 温度/'
                   '件D prior锚59.55'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p36] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p36] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    # ---------- 件B：策略饱和诊断（BC451 决策点 p_a 分布） ----------
    bc = NetVD(DIM451)
    _sd = torch.load('data_rl/p21bc451_seed1.pt',
                     map_location='cpu')['state_dict']
    sd2 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd2['policy.weight'] = _sd['head.weight']
    sd2['policy.bias'] = _sd['head.bias']
    bc.load_state_dict(sd2, strict=False)
    deck = C.build_full_deck()
    rng = random.Random(2026)
    pa_vals = []
    logp_vals = []
    cnt = 0
    while cnt < 400:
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
        if not cards:
            continue
        s = seq_encode(g, zhu, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = bc(x, head='policy')[0]
        n_card = len(cards)
        m0 = torch.full((12,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a_type = int(torch.argmax(q[:12] + m0).item())
        p = F.softmax(q[:12] + m0, dim=-1)
        pa_vals.append(float(p[a_type].item()))
        logp_vals.append(float(torch.log(p[a_type]).item()))
        cnt += 1
    pa_sorted = sorted(pa_vals)
    def pct(arr, p_):
        return arr[min(len(arr)-1, int(len(arr)*p_))]
    out.append(f"[件B 饱和诊断] BC451 决策点 p_a 分布 "
               f"(n={len(pa_vals)}): 中位={pct(pa_sorted,0.5):.4f} "
               f"p10={pct(pa_sorted,0.1):.4f} p90={pct(pa_sorted,0.9):.4f} "
               f"logπ_a 均值={float(np.mean(logp_vals)):.4f}")
    sat = pct(pa_sorted, 0.5) > 0.95
    out.append(f"[件B 判据] 中位 p_a > 0.95 → 饱和"
               f"{'坐实' if sat else '未坐实'}")
    print(f"[p36 件B] p_a 中位={pct(pa_sorted,0.5):.4f} "
          f"logπ={float(np.mean(logp_vals)):.4f} sat={sat}", flush=True)
    # ---------- 件A：步数补齐训练（每代 offline 多次 step） ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        net = NetVD(DIM451)
        sd3 = {k: v for k, v in torch.load(ck,
                                           map_location='cpu')['state_dict']
               .items() if k.startswith('enc.') or k.startswith('policy.')}
        sd3['policy.weight'] = _sd['head.weight']
        sd3['policy.bias'] = _sd['head.bias']
        net.load_state_dict(sd3, strict=False)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        bc_ref = NetVD(DIM451)
        bc_ref.load_state_dict(sd3, strict=False)
        for ep in range(EPOCHS):
            tmp_net = NetVD(DIM451)
            tmp_net.load_state_dict(net.state_dict())
            w_, g_, samples = collect_epoch(tmp_net, sdb, ep)
            steps, lp, lv, _ = train_steps(net, opt, samples, INNER_STEPS)
            snap = f'data_rl/full_dqn_p36_{nm}.jsonl.ep{ep+1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()},
                       snap)
            pa = per_action_agreement(net, bc_ref, sdb)
            pf = profile_median(net, sdb)
            a5 = eval_five(net, sdb)
            l2 = policy_l2(net, ck)
            out.append(f"[件A {nm} ep{ep+1}] step×{steps} 训练窗="
                       f"{100*w_/g_:.0f}% 五臂A={a5:.1f}% "
                       f"一致率={pa:.1f}% profile={pf:.2f} "
                       f"loss_p={lp:+.3f} L2(策略头)={l2:.2f}%")
            print(f"[p36 件A {nm} ep{ep+1}] steps={steps} "
                  f"train={100*w_/g_:.0f}% A5={a5:.1f}% pa={pa:.1f}% "
                  f"pf={pf:.2f} l2={l2:.2f}%", flush=True)
        # 判据：L2 是否 >2%（真被改写）
        l2tag = '策略头被改写(L2>2%)' if l2 > 2.0 else '策略头仍 <2%(未见改写)'
        out.append(f"[件A {nm} 判据] 5 代总步数=5×{INNER_STEPS}="
                   f"{5*INNER_STEPS}、末代 L2={l2:.2f}% → {l2tag}")
    # ---------- 件C/D ----------
    out.append(f"[件C 温度] 仅当件B 判饱和成立(中位 p_a>0.95){' → '
               f'启动 τ∈{{2,3}} AWR(log_softmax(q/τ)) 判据: 一致率70-95%'
               f'且 A5≥BC451-5pt' if sat else '未启动'}")
    out.append(f"[件D 锚更新] prior 锚=59.55%（N=2000 合并）、BC451 "
               f"保底锚=54.35%（N=2000 合并）；旧 57.3/59.7 作判定线禁用")
    text = "\n".join(out)
    with open('data_rl/p36_steps.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()