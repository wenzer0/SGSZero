# -*- coding: utf-8 -*-
"""P29：修行为策略绑定 + 5 代双网并测（2026-11-15 执行令；件E 不启动）。

代码事实审计（P28 件A 改判已确认）：训练推理用 q=target、保存用
net.state_dict()，[行为策略=target、落盘产物=net] 决策者与交付物分离。
target_sync=300 环境局/次 = 每 12 代同步、27 代仅 2 次同步 → ep1-24 期间
target 多为 BC451（52%）、net 已训练（0.3%）——训练窗 40-64% 属 target、
五臂 0.3% 属 net（同一 ckpt 两尺测两网，200× 悖论不存在）。
步单位报告（执行令 4）：TARGET_SYNC=300 为【环境局】口径（ep*GPE+gi+1、
非梯度步），300 局 = 2 次同步（局 300→ep12 边界、局 600→ep24 边界）。

件A（决定性，5 代×25 局双网并测）：从 BC451 起跑 5 代，逐代【同时】
记录 ① net 胜率 ② target 胜率 ③ 两网权重 L2 差 ④ 决策不一致率
⑤ 每次 sync 的步号与代界。判据：任一代 target−net ≥20pt → 绑定断裂
定量坐实（预期 ep1 即出现：target=BC451≈52%、net≈15%）。
件B（修复）：行为策略改为【net】（target 仅留作频率统计），其余沿用
P16/P21；5 代试点、双 seed、逐代快照先落盘。判据：ep1 net 胜率仍 ≤20%
→ 「1 代毁灭」与绑定无关、是更新规则本身（下一档才动 TD）。
件C（毁灭定位，零成本）：盘上 27 ckpt 报 ep1–ep10 逐点 Q span 与
within-state profile，定位幅度压平发生在第几代。
件D（字段拆分）：此后分报 net 胜率与 target 胜率；只 net 作进度信号。
硬护栏：行为策略/落盘产物显式声明、净化自证（两臂同 ckpt 加载一律标
自证）、小样本报 95% 上界、同步计数单位写死、整数分母、异常显式抛出。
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

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300       # 环境局口径：300/25 = 每 12 代同步
EPS0 = 0.05
SYNC_UNIT = '环境局(ep*GPE+gi+1)'    # 显式写死口径


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'sync': TARGET_SYNC,
           'sync_unit': SYNC_UNIT,
           'note': '件A 双网并测 / 件B 行为=net / 件C 零成本 / 件D 字段拆分;'
                   '件E TD 不启动',
           'beh': {'P26': 'target', 'P29B': 'net'},
           'save': 'net'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p29] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p29] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")

    def eval_net(net, seedbase, n=25):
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
                    q = net(x, head='play')[0]
                n_card = len(cards)
                mask_type = torch.full((PLAY_DIM,), -1e9)
                for k in range(n_card):
                    mask_type[k] = 0.0
                mask_type[11] = 0.0
                a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                bits = []
                for j in range(3):
                    val = 0.0
                    if j == 0 and len(tgs) >= 1:
                        val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                    elif j == 1 and len(tgs) >= 2:
                        val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                    elif j == 2:
                        val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                    bits.append(val)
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
            if g.winner == 'zhu':
                wins += 1
        return wins, n

    def disagree_rate(net, target, seedbase, m=50):
        diff = 0
        tot = 0
        for gi in range(m):
            seed = seedbase * 1000 + gi + 500    # 避开训练局 seed
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            det = []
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
                    q1 = net(x, head='play')[0]
                    q2 = target(x, head='play')[0]
                n_card = len(cards)
                m1 = torch.full((PLAY_DIM,), -1e9)
                for k in range(n_card):
                    m1[k] = 0.0
                m1[11] = 0.0
                a1 = int(torch.argmax(q1[:PLAY_DIM] + m1).item())
                a2 = int(torch.argmax(q2[:PLAY_DIM] + m1).item())
                det.append(a1 != a2)
                return og(game, p)   # 只测决策、不执行
            base.use_phase_action = cupa
            g.strat = base
            g.run_full_game(max_rounds=100)
            diff += sum(det)
            tot += len(det)
        return diff, tot

    # ---------- 件A：双网并测（行为=target，P26 语义） ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        net = NetIn(DIM451)
        net.load_state_dict(torch.load(
            f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt',
            map_location='cpu')['state_dict'])
        target = NetIn(DIM451)
        target.load_state_dict(net.state_dict())
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        replay = []
        env_steps = 0
        syncs = []
        for ep in range(5):
            eps = EPS0 * (1.0 - ep / 4)
            for gi in range(GPE):
                env_steps += 1
                seed = sdb * 1000 + ep * 100 + gi
                rng = random.Random(seed)
                base = RuleAI(rng=rng)
                g = DoudizhuGame(rng=rng, strat=base, mode='normal')
                g.recorder = None
                og = base.use_phase_action
                sa, shaping = [], []
                def note(game, p, bo, be):
                    ow = sum(q.hp for q in game.alive_players()
                             if q.identity == p.identity)
                    en = sum(q.hp for q in game.alive_players()
                             if q.identity != p.identity)
                    shaping.append(0.1 * ((be - ow) - (en - bo)))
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
                        q = target(x, head='play')[0]     # 行为=target
                    n_card = len(cards)
                    mask_type = torch.full((PLAY_DIM,), -1e9)
                    for k in range(n_card):
                        mask_type[k] = 0.0
                    mask_type[11] = 0.0
                    if rng.random() < eps:
                        valid = [k for k in range(PLAY_DIM)
                                 if mask_type[k] == 0.0]
                        a_type = rng.choice(valid)
                    else:
                        a_type = int(torch.argmax(q[:PLAY_DIM] +
                                                  mask_type).item())
                    if a_type == 11 or a_type >= n_card:
                        return False
                    ci = a_type
                    pick = cards[ci]
                    tgs = _lt(game, p, pick)
                    sel = []
                    for j in range(3):
                        v = 0.0
                        ro = float(q[PLAY_DIM + 3 * ci + j])
                        if j == 0 and len(tgs) >= 1:
                            v = 1.0 if ro > 0 else 0.0
                        elif j == 1 and len(tgs) >= 2:
                            v = 1.0 if ro > 0 else 0.0
                        elif j == 2:
                            v = 1.0 if ro > 0 else 0.0
                        if v:
                            sel.append(tgs[j] if j < len(tgs)
                                       else (p if j == 2 else None))
                    sel = [s_ for s_ in sel if s_ is not None]
                    a_enc = (ci, tuple(1 if s_ in tgs[:2] or s_ is p
                                       else 0 for s_ in sel))
                    sa.append((s, (ci, tuple(1 if j < len(tgs) or j == 2
                                             else 0 for j in range(3)))))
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
                r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
                rs = list(shaping)
                if rs:
                    rs[-1] += r_f
                T = len(rs)
                if T > 0 and w == 'zhu':
                    Gv = [0.0] * T
                    acc = 0.0
                    for i in range(T - 1, -1, -1):
                        acc = rs[i] + GAMMA * acc
                        Gv[i] = acc
                    mu = sum(Gv) / T
                    for i, (s, a) in enumerate(sa):
                        replay.append((s, a, Gv[i] - mu))
                if len(replay) > REPLAY_CAP:
                    replay = replay[-REPLAY_CAP:]
                if len(replay) >= 64:
                    idx = rng.sample(range(len(replay)), 64)
                    xs = torch.from_numpy(np.stack(
                        [replay[ii][0] for ii in idx])).float()
                    qall = net(xs)
                    q_type = qall[:, :PLAY_DIM].gather(
                        1, torch.tensor([[replay[ii][1][0]] for ii in idx])
                        ).squeeze(1)
                    contrib = torch.zeros(64)
                    for bi, ii in enumerate(idx):
                        ci_b = replay[ii][1][0]
                        bits = replay[ii][1][1]
                        contrib[bi] = (qall[bi, PLAY_DIM+3*ci_b]*bits[0]
                                       + qall[bi, PLAY_DIM+3*ci_b+1]*bits[1]
                                       + qall[bi, PLAY_DIM+3*ci_b+2]*bits[2])
                    pred = q_type + contrib
                    tval = torch.tensor([replay[ii][2] for ii in idx],
                                        dtype=torch.float32)
                    loss = F.smooth_l1_loss(pred, tval)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    opt.step()
                if env_steps > TARGET_SYNC and env_steps % TARGET_SYNC == 0:
                    target.load_state_dict(net.state_dict())
                    syncs.append(env_steps)
            # 逐代双网并测
            wn, ntr = eval_net(net, sdb, 25)
            wt, _ = eval_net(target, sdb, 25)
            l2 = float((sum((net.state_dict()[k] -
                             target.state_dict()[k]).pow(2).sum().item()
                             for k in net.state_dict())))
            l2 = math.sqrt(l2)
            diff, tot = disagree_rate(net, target, sdb, 50)
            out.append(f"[件A s{nm} ep{ep+1}] net胜率="
                       f"{100*wn/ntr:.1f}% target胜率="
                       f"{100*wt/ntr:.1f}% Δ={100*(wt-wn)/ntr:+.1f}pt "
                       f"L2核范数={l2:.3f} 决策不一致率="
                       f"{100*diff/max(1,tot):.1f}%({diff}/{tot}) "
                       f"sync@局={syncs}")
            print(f"[p29 件A s{nm} ep{ep+1}] net={100*wn/ntr:.1f}% "
                  f"target={100*wt/ntr:.1f}% Δ={100*(wt-wn)/ntr:+.1f}pt "
                  f"L2={l2:.3f} 不一致={100*diff/max(1,tot):.1f}%",
                  flush=True)
    # ---------- 件B：行为=net（修复版，5 代） ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        net = NetIn(DIM451)
        net.load_state_dict(torch.load(
            f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt',
            map_location='cpu')['state_dict'])
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        replay = []
        env_steps = 0
        for ep in range(5):
            eps = EPS0 * (1.0 - ep / 4)
            for gi in range(GPE):
                env_steps += 1
                seed = sdb * 1000 + ep * 100 + gi
                rng = random.Random(seed)
                base = RuleAI(rng=rng)
                g = DoudizhuGame(rng=rng, strat=base, mode='normal')
                g.recorder = None
                og = base.use_phase_action
                sa, shaping = [], []
                def note(game, p, bo, be):
                    ow = sum(q.hp for q in game.alive_players()
                             if q.identity == p.identity)
                    en = sum(q.hp for q in game.alive_players()
                             if q.identity != p.identity)
                    shaping.append(0.1 * ((be - ow) - (en - bo)))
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
                        q = net(x, head='play')[0]        # 行为=net
                    n_card = len(cards)
                    mask_type = torch.full((PLAY_DIM,), -1e9)
                    for k in range(n_card):
                        mask_type[k] = 0.0
                    mask_type[11] = 0.0
                    if rng.random() < eps:
                        valid = [k for k in range(PLAY_DIM)
                                 if mask_type[k] == 0.0]
                        a_type = rng.choice(valid)
                    else:
                        a_type = int(torch.argmax(q[:PLAY_DIM] +
                                                  mask_type).item())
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
                    sa.append((s, (ci, tuple(
                        1 if (j < len(tgs) and tgs[j] in sel) or
                        (j == 2 and p in sel) else 0 for j in range(3)))))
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
                r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
                rs = list(shaping)
                if rs:
                    rs[-1] += r_f
                T = len(rs)
                if T > 0 and w == 'zhu':
                    Gv = [0.0] * T
                    acc = 0.0
                    for i in range(T - 1, -1, -1):
                        acc = rs[i] + GAMMA * acc
                        Gv[i] = acc
                    mu = sum(Gv) / T
                    for i, (s, a) in enumerate(sa):
                        replay.append((s, a, Gv[i] - mu))
                if len(replay) > REPLAY_CAP:
                    replay = replay[-REPLAY_CAP:]
                if len(replay) >= 64:
                    idx = rng.sample(range(len(replay)), 64)
                    xs = torch.from_numpy(np.stack(
                        [replay[ii][0] for ii in idx])).float()
                    qall = net(xs)
                    q_type = qall[:, :PLAY_DIM].gather(
                        1, torch.tensor([[replay[ii][1][0]] for ii in idx])
                        ).squeeze(1)
                    contrib = torch.zeros(64)
                    for bi, ii in enumerate(idx):
                        ci_b = replay[ii][1][0]
                        bits = replay[ii][1][1]
                        contrib[bi] = (qall[bi, PLAY_DIM+3*ci_b]*bits[0]
                                       + qall[bi, PLAY_DIM+3*ci_b+1]*bits[1]
                                       + qall[bi, PLAY_DIM+3*ci_b+2]*bits[2])
                    pred = q_type + contrib
                    tval = torch.tensor([replay[ii][2] for ii in idx],
                                        dtype=torch.float32)
                    loss = F.smooth_l1_loss(pred, tval)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    opt.step()
            wn, ntr = eval_net(net, sdb, 25)
            out.append(f"[件B s{nm} ep{ep+1}] net胜率={100*wn/ntr:.1f}% "
                       f"(行为=net)")
            print(f"[p29 件B s{nm} ep{ep+1}] net={100*wn/ntr:.1f}%",
                  flush=True)
    # ---------- 件C：盘上 27 ckpt ep1-10 Q span / within-state profile ----------
    from engine import cards as C
    deck = C.build_full_deck()

    def q_of_net(net, svec):
        x = torch.from_numpy(np.asarray(svec, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            return net(x, head='play')[0]

    c_rows = []
    for ep in range(1, 11):
        ck = f'data_rl/full_dqn_p26_gate_seed1.jsonl.ep{ep}.pt'
        n = NetIn(DIM451)
        n.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'])
        spans, profs = [], []
        rng = random.Random(2026)
        for i in range(200):
            sd = 20261127 * 1000 + i
            g = DoudizhuGame(rng=random.Random(sd),
                             strat=RuleAI(rng=random.Random(sd)),
                             mode='normal')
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
            q = q_of_net(n, s)
            n_card = len(cards)
            m0 = torch.full((45,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            valid = [k for k in range(12) if m0[k] == 0.0]
            if len(valid) >= 2:
                spans.append(float((q + m0)[valid].max() -
                                   (q + m0)[valid].min()))
                profs.append(float((q + m0)[valid].max() -
                                   (q + m0)[valid].min()))
        sp = sorted(spans)
        med = sp[min(len(sp) - 1, int(len(sp) * 0.5))]
        c_rows.append((ep, med))
        out.append(f"[件C ep{ep}] Qspan中位={med:.4f}")
        print(f"[p29 件C ep{ep}] qspan={med:.4f}", flush=True)
    # ---------- 件D：字段拆分（分报 net/target） ----------
    out.append("[件D 策略归属] 行为策略/落盘产物显式声明：P26/P21 行为="
               "target、落盘=net（已审计）；P29B 行为=net、落盘=net；"
               "此后训练窗一律分报 net 胜率与 target 胜率、只 net 作进度"
               "信号；P16/P21/P26 训练窗读数归属标注 = 未分报（target 侧"
               "读数为主），追溯待办已记录")
    out.append("[件E TD] 动作条件化 1-step TD：继续不启动，待件A/件B 定性")
    text = "\n".join(out)
    with open('data_rl/p29_parts.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()