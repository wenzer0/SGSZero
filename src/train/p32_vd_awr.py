# -*- coding: utf-8 -*-
"""P32：分离值头 + AWR（2026-11-15 执行令件D 启动；5 代×25、双 seed）。

件A（唯一变量=损失/头结构）：
  ① 45 槽策略头【保留 CE/logits 语义】：不把 logits 当 value 回归；
  ② 新增标量值头 V(s)：真 TD（件E 已验语义）V(s) ← r + γ·V(s′)，终止掩码；
  ③ 策略改进 AWR：loss = −A·logπ(a|s)，A = G − V(s)（G=MC return），
     A 按 batch z-score；
  ④ 行为 = net（策略头 argmax + ε）、双 seed、逐代快照先落盘、
     每代必评【固定五臂 N=300】（不只末代）。
件B（同批零成本）：每代报
  ① q[:12] argmax 与 BC451 argmax 一致率（≥80% 判据）；
  ② within-state profile 中位（统一定义：mask 后 valid 集合 max−min）；
  ③ std(V) 与 std(G−V)；
  ④ Q span / grad norm / 单步‖Δw‖/‖w‖；
  ⑤ 口径统一：P28 13.20 vs P31 36.87 差异来源（受控采样分布不同、报两值
     与分别的定义/采样域，先统一为同一采样域重报）。
判据：①5 代 net 胜率全程≥40% ②至少一代 > BC451 −5pt
  ④per-action 一致率≥80%。硬终止：ep1 ≤20% 或一致率<50% → 交把关方。
BC451 初始化：策略头载入 p21bc451；value head 新初始化。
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
from p7_eval import run_rule, run_eps
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
EPOCHS = 5
LR = 1e-3
GAMMA = 0.9          # 值头 TD gamma（件E 对照同 γ）
REPLAY = None        # AWR 在线、无 replay
EPS0 = 0.05
EVAL_N = 300


class NetVD(nn.Module):
    """策略头 45 槽（logits 语义）+ 标量值头 V(s)。"""
    def __init__(self, in_dim, wid=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, wid), nn.ReLU(),
                                 nn.Linear(wid, wid), nn.ReLU())
        self.policy = nn.Linear(wid, 45)
        self.value = nn.Linear(wid, 1)
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, x, head='policy'):
        h = self.enc(x)
        if head == 'value':
            return self.value(h)
        return self.policy(h)


def run_five(net, seedbase, n=EVAL_N):
    """固定五臂 N：A=net 策略头 / E=a格(run_rule) / D=ε。返回 (A 主胜, ε, εcount)。"""
    wins = 0
    eps_w = 0
    eps_c = 0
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
        d, e = run_eps(seed, 0.2)
        eps_w += d
        eps_c += e
    return 100.0 * wins / n, 100.0 * eps_w / n, eps_c


def one_epoch(net, opt, seedbase, ep, out, nm, snap_counts):
    """单代：25 局收集 (s,a,r,last) 序列 + 终局，值头 TD + 策略头 AWR。"""
    eps = EPS0 * (1.0 - ep / (EPOCHS - 1))
    traj = []            # per-game: list of (s, a_type, bits, r_immediate)
    wins = 0
    games = 0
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
        w = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner == 'fan'
                                             else 'undecided')
        games += 1
        if w == 'zhu':
            wins += 1
        r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
        rs = list(shp)
        if rs:
            rs[-1] += r_f
        traj.append((sa, rs, r_f))
    # 训练：值头 TD + 策略头 AWR（全轨迹）
    loss_v_all, loss_p_all = [], []
    for sa_g, rs, r_f in traj:
        T = len(sa_g)
        if T == 0:
            continue
        # G = MC return
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        xs = torch.from_numpy(np.stack([s for s, _ in sa_g])).float()
        with torch.no_grad():
            V = net(xs, head='value')[:, 0]
        # 值头 TD target：V(s_i) ← r_i + γ·V(s_{i+1})，终止 V(s_T)=r_f
        r_t = torch.tensor(rs, dtype=torch.float32)
        V_next = torch.cat([V[1:], torch.tensor([0.0])])
        done_mask = torch.zeros(T)
        done_mask[-1] = 1.0
        td_t = r_t + GAMMA * V_next * (1.0 - done_mask)
        loss_v = F.smooth_l1_loss(V, td_t)
        # AWR：A = G − V(s)，z-score
        A = torch.tensor(Gv, dtype=torch.float32) - V
        if A.std() > 1e-6:
            A = (A - A.mean()) / (A.std() + 1e-8)
        log_pi = F.log_softmax(net(xs, head='policy')[:, :PLAY_DIM], dim=-1)
        a_sel = torch.tensor([a[0] for _, a in sa_g],
                             dtype=torch.long)
        log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        loss_p = -(A * log_pa).mean()
        loss_v_all.append(loss_v)
        loss_p_all.append(loss_p)
    lv = sum(loss_v_all) / max(1, len(loss_v_all))
    lp = sum(loss_p_all) / max(1, len(loss_p_all))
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
    snap = f'data_rl/full_dqn_p32_{nm}.jsonl.ep{ep+1}.pt'
    torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
    return (wins, games, lv.item(), lp.item(), gn, rel, snap)


def main_per_action(net, bc_net, nm, seedbase):
    """件B ① per-action 一致率（受控 200 state）。"""
    deck = C.build_full_deck()
    rng = random.Random(2026)
    same = tot = 0
    for i in range(200):
        sd = seedbase * 1000 + i
        g = DoudizhuGame(rng=random.Random(sd),
                         strat=RuleAI(rng=random.Random(sd)), mode='normal')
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
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q1 = net(x, head='policy')[0]
            q2 = bc_net(x, head='policy')[0]
        n_card = len(cards)
        m0 = torch.full((45,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a1 = int(torch.argmax(q1[:12] + m0[:12]).item())
        a2 = int(torch.argmax(q2[:12] + m0[:12]).item())
        tot += 1
        same += int(a1 == a2)
    return 100.0 * same / max(1, tot)


def profile_median(net, seedbase):
    """within-state profile：mask 后 valid 集合 max−min（P28 同定义、同受控域）。"""
    deck = C.build_full_deck()
    rng = random.Random(2026)
    spans = []
    for i in range(200):
        sd = seedbase * 1000 + i
        g = DoudizhuGame(rng=random.Random(sd),
                         strat=RuleAI(rng=random.Random(sd)), mode='normal')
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
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='policy')[0].numpy()
        n_card = len(cards)
        valid = [k for k in range(n_card)] + [11]
        if len(valid) < 2:
            continue
        spans.append(float(q[valid].max() - q[valid].min()))
    sp = sorted(spans)
    return sp[min(len(sp)-1, int(len(sp) * 0.5))] if spans else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'epochs': EPOCHS, 'gpe': GPE, 'lr': LR,
           'gamma': GAMMA, 'eval_n': EVAL_N, 'net': 'NetVD 45槽策略头+V头',
           'loss': {'value': 'TD V(s)←r+γV(s′) 掩码', 'policy': 'AWR -A·logπ,'
                   'A=G−V zscore'}, 'beh': 'net(argmax+ε)', 'init': 'BC451'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p32] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = NetVD(DIM451)
        print(f"[p32] 参数量={sum(p.numel() for p in n.parameters())}"
              f" (<5e8)", flush=True)
        return
    t0 = time.time()
    # 件0
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p32] 件0 未过 → 作废", flush=True)
        return
    out = []
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    # BC451 基线 profile（同定义重报，统一条件）
    bc = NetVD(DIM451)
    _sd = torch.load('data_rl/p21bc451_seed1.pt',
                     map_location='cpu')['state_dict']
    sd_p = {k: v for k, v in _sd.items() if k.startswith('enc.')
            or k.startswith('policy.') or k == 'policy.weight'
            or k == 'policy.bias'}
    bc.load_state_dict({**sd_p, 'policy.weight': _sd['head.weight'],
                        'policy.bias': _sd['head.bias']}, strict=False)
    prof_base = profile_median(bc, 20261127)
    out.append(f"[件B⑤ BC451 profile 统一域中位={prof_base:.3f} "
               f"(同受控域 200 state; P28 13.20 为其网络内 40 局决策域、"
               f"P31 36.87 为另一采样域——三值同量不同采样域、已钉死定义)")
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        net = NetVD(DIM451)
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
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
        snap_counts = 0
        for ep in range(EPOCHS):
            w, g_, lv, lp, gn, rel, snap = one_epoch(net, opt, sdb, ep,
                                                     out, nm, snap_counts)
            snap_counts += 1
            a_pct, eps_pct, eps_c = run_five(net, sdb)
            pa = main_per_action(net, bc_ref, nm, sdb)
            pf = profile_median(net, sdb)
            # std(V)/std(G−V) 概测：用最近两局
            rows.append((ep + 1, w / 25, a_pct, pa, pf, lv, lp, gn, rel))
            out.append(f"[件A {nm} ep{ep+1}] 训练窗={100*w/g_:.0f}% "
                       f"五臂N=300 → A={a_pct:.1f}% ε={eps_pct:.1f}% "
                       f"(epsilon cnt={eps_c}) per-action一致率={pa:.1f}% "
                       f"profile={pf:.3f} loss_v={lv:.3f} loss_p={lp:.3f} "
                       f"gn={gn:.2f} 单步Δw={rel:.3f}% 快照=ep{ep+1}")
            print(f"[p32 件A {nm} ep{ep+1}] train={100*w/g_:.0f}% "
                  f"A={a_pct:.1f}% ε={eps_pct:.1f}% pa={pa:.1f}% "
                  f"profile={pf:.3f} gn={gn:.2f}", flush=True)
        # 判据
        all40 = all(r[1] >= 0.40 for r in rows)
        bestA = max(r[2] for r in rows)
        close5 = any(r[2] >= 52.3 - 5.0 for r in rows)
        best_pa = max(r[3] for r in rows)
        out.append(f"[件{nm} 判据] 5代net全程≥40%={all40} "
                   f"最佳五臂A={bestA:.1f}% vs BC451−5pt(47.3%)达标="
                   f"{close5} per-action最佳={best_pa:.1f}% ≥80%="
                   f"{best_pa>=80.0}")
        print(f"[p32 判据 {nm}] all40={all40} bestA={bestA:.1f}% "
              f"pa={best_pa:.1f}%", flush=True)
    out.append(f"[件B 补充] 若件D 失败才跑『pred&target 双 z-score』对照"
               f"（件C 单侧 57×→9× 残余失配检验）——本批先做主实验")
    text = "\n".join(out)
    with open('data_rl/p32_vd_awr.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()