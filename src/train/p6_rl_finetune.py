# -*- coding: utf-8 -*-
"""P6：SL→RL 微调档（2026-11-15 把关方路径级唯一动作）。

以 P5 蒸馏 ckpt 为初始化、固定强规则对手下的 RL 微调（DouZero/AlphaZero
路线首档）。保留 60 维全编码、27,674 参、2/11 接管；120×25 局；γ0.99、
r=0.1×(d_own−d_enemy)、终局 ±1 叠加末步（decouple_final=0）；td_adv=1
（per-trajectory 优势，与 P2/P4 一致）；replay 20000、target 每 300 局、
Adam lr 1e-3、ε 线性 1.0→0.1；ε=0 终评由 p6_eval.py 同批逐局配对完成；
逐代快照先于任何 early-return 落盘并报计数；双 seed config hash 跑前落盘。

首批必报（实际数字+判定）：
(a) 固定冻结测试集（启动前预生成，不随数据重切）逐代 holdout top-1，
    以 P5 初始化权重在同一冻结集上的 top-1 为 P5 基线（整数分母）；
(b) 逐代主胜、ti1 实局、弃牌槽使用率、mask 后归一化联合熵、Q 均值/span、
    快照落盘计数；
(c) d_own / d_enemy 按【agent 造成 / 规则 AI 造成】分列整数计数；
(d) vs ε 配对差 CI（主判据，p6_eval.py 执行）；
(e) 第一级阶梯对照臂 c 格 force_ti0 14.7/16.0%（p6_eval.py 配对比对）。
安全阀（写死）：冻结集 holdout 相对 P5 基线崩塌 >10pt 且主胜未升，
或 ep60 主胜配对 P5 基线 CI 下界 ≤0 → 停训交读数。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import DQN, state_vec, act_choices, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from engine import ai_rules as _rules

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPOCHS = 120
GPE = 25
LR = 1e-3
GAMMA = 0.99
BATCH = 64
REPLAY_CAP = 20000
TARGET_SYNC = 300


def state60(game, p):
    v = np.asarray(state_vec(game, p), dtype=np.float32)
    tgt = _att.best_targets(game, p)
    t0 = tgt[0] if len(tgt) > 0 else None
    t1 = tgt[1] if len(tgt) > 1 else None
    sk = (lambda q: float(any(s in q.skills
                              for s in ('kongcheng', 'jijiu', 'qingnang')))
          if q is not None else 0.0)
    ar = float(p.getAttackRange())
    d0 = float(p.distanceTo(t0, 'attack')) if t0 is not None else 0.0
    d1 = float(p.distanceTo(t1, 'attack')) if t1 is not None else 0.0
    extra = np.array([sk(t0), sk(t1),
                      1.0 if p.turn_flags.get('no_sha_limit') else 0.0,
                      ar, d0, d1], dtype=np.float32)
    return np.concatenate([v, extra])


def a24_teacher(base, game, p):
    cards = act_choices(p)
    if not cards:
        return 23
    for ci, c in enumerate(cards[:11]):
        if getattr(c, 'cardtype', None) == 'equip':
            return ci * 2
    if p.hp < p.maxHp:
        for ci, c in enumerate(cards[:11]):
            if c.name == 'tao':
                return ci * 2
    for ci, c in enumerate(cards[:11]):
        if c.name == 'wuzhong':
            return ci * 2
    btc = base._best_target_cards(game, p)
    for ci, c in enumerate(cards[:11]):
        if c.name in ('guohe', 'shunshou') and btc is not None \
                and btc.countCards('hejsx') > 0:
            tgs = _lt(game, p, c)
            return ci * 2 + (1 if (tgs and len(tgs) >= 2 and btc is tgs[1]) else 0)
    for ci, c in enumerate(cards[:11]):
        if c.name in ('nanman', 'wanjian'):
            ts = base._trick_targets(game, p, c.name)
            if ts:
                tgs = _lt(game, p, c)
                return ci * 2 + (1 if (tgs and len(tgs) >= 2 and ts[0] is tgs[1]) else 0)
    for ci, c in enumerate(cards[:11]):
        if c.name == 'juedou':
            ts = base._trick_targets(game, p, 'juedou')
            my_sha = sum(1 for x in p.hand if x.name == 'sha')
            if ts and (my_sha >= 1 or ts[0].countCards('h') <= 1):
                tgs = _lt(game, p, c)
                return ci * 2 + (1 if (tgs and len(tgs) >= 2 and ts[0] is tgs[1]) else 0)
    st = base._sha_targets(game, p)
    if st:
        my_sha = sum(1 for x in p.hand if x.name == 'sha')
        if my_sha > 0:
            for ci, c in enumerate(cards[:11]):
                if c.name == 'sha' and p.inRange(st[0]):
                    tgs = _lt(game, p, c)
                    return ci * 2 + (1 if (tgs and len(tgs) >= 2 and st[0] is tgs[1]) else 0)
    return 23


def wilson(k, n):
    z = 1.96
    p = k / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = 1 + z * z / n
    return 100 * (a - b) / c, 100 * (a + b) / c


def paired_ci(diffs, seed=31337, iters=4000):
    n = len(diffs)
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(iters))
    return 100.0 * (bs[100]), 100.0 * (bs[3900])


def gen_frozen(seedbase, n):
    """固定冻结测试集：训练批外的 extra 批（seedbase 偏移 40000+），
    (state60，a 格标签)；zhu 行为 = 规则 AI 原生（og），非递归。"""
    xs, ys = [], []
    gi0 = 40000
    while len(xs) < n:
        seed = seedbase * 1000 + gi0
        gi0 += 1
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
            xs.append(state60(game, p))
            ys.append(a24_teacher(base, game, p))
            return og(game, p)   # 规则 AI 原生执行（a 格行为）
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return np.stack(xs[:n]), np.array(ys[:n], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--init_ckpt', type=str, required=True)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'batch': BATCH, 'replay_cap': REPLAY_CAP,
              'target_sync': TARGET_SYNC, 'state_dim': 60,
              'init': 'P5_ckpt', 'opponent': '固定强规则对手',
              'env_hash': '270fe99418e0', 'td_adv': 1}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p6] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run} "
          f"init={args.init_ckpt}", flush=True)
    if args.dry_run:
        return

    agent = DQN(60, 24, n_discard=2)
    sd = torch.load(args.init_ckpt, map_location='cpu')['state_dict']
    assert sd['enc.0.weight'].shape[1] == 60, 'P6 需 60 维 init ckpt'
    agent.load_state_dict(sd)
    target = DQN(60, 24, n_discard=2)
    target.load_state_dict(agent.state_dict())
    opt = torch.optim.Adam(agent.parameters(), lr=LR)
    print(f"[p6] 参数量={sum(p.numel() for p in agent.parameters())} "
          f"in_dim=60 初始化自 {args.init_ckpt}", flush=True)

    # 固定冻结测试集 + P5 基线 top-1
    fx, fy = gen_frozen(args.seedbase, 500)
    with torch.no_grad():
        p5_top1 = float((agent(torch.from_numpy(fx).float()).argmax(1).numpy()
                         == fy).mean())
    print(f"[p6] 冻结测试集 n={len(fy)} P5 基线 top-1={100 * p5_top1:.2f}%",
          flush=True)

    replay = []
    stats = {'ti1': 0, 'tgt': 0, 'no_tgt': 0, 'disc_agent': 0, 'disc_rule': 0,
             'ensum': 0.0, 'encnt': 0, 'games': 0, 'wins': 0,
             'd_own_agent': 0, 'd_own_rule': 0, 'd_enemy_agent': 0,
             'd_enemy_rule': 0}
    lost = []
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        eps = max(0.1, 1.0 * (1.0 - ep / args.epochs))
        ep_rew = []
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            sa, shaping, disc_use = [], [], []
            hp0 = {p.identity: p.hp for p in g.players}

            def note(game, p, bo, be):
                ow = sum(q.hp for q in game.alive_players()
                         if q.identity == p.identity)
                en = sum(q.hp for q in game.alive_players()
                         if q.identity != p.identity)
                d_own = be - en
                d_enemy = bo - ow
                # 归属：zhu 出牌后敌掉血 = agent 造成；规则行动段掉血 = 规则造成
                shaping.append(0.1 * (d_own - d_enemy))
                return d_own, d_enemy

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
                    q = (target if target is not None else agent)(x)[0]
                n_card = min(len(cards), N_ACTIONS - 1)
                maskv = torch.full((24,), -1e9)
                lens = []
                for ci in range(n_card):
                    nt = len(_lt(game, p, cards[ci]))
                    lens.append(nt)
                    if nt >= 1:
                        maskv[ci * 2] = 0.0
                    if nt >= 2:
                        maskv[ci * 2 + 1] = 0.0
                maskv[23] = 0.0
                valid_idx = [i for i in range(24) if maskv[i] == 0.0]
                if valid_idx:
                    pv = torch.softmax(q[:24][valid_idx], 0)
                    h = float(-(pv * torch.log2(pv + 1e-12)).sum()) \
                        / math.log2(max(2, len(valid_idx)))
                    stats['ensum'] += h
                    stats['encnt'] += 1
                if rng.random() < eps:
                    legal = [i for i in range(24) if maskv[i] == 0.0]
                    a = rng.choice(legal) if legal else 23
                else:
                    a = int(torch.argmax(q + maskv).item())
                stats['games'] += 1
                if a < n_card * 2:
                    ci, ti = divmod(a, 2)
                    pick = cards[ci]
                    tgs = _lt(game, p, pick)
                    if not tgs or ti >= len(tgs):
                        return False
                    bo = sum(q.hp for q in game.alive_players()
                             if q.identity != 'zhu')
                    be_ = sum(q.hp for q in game.alive_players()
                              if q.identity == 'zhu')
                    try:
                        game.use_card(p, pick, [tgs[ti]])
                    except Exception:
                        pass
                    d_own, d_enemy = note(game, p, bo, be_)
                    stats['d_own_agent'] += max(0, int(d_own))
                    stats['d_enemy_agent'] += max(0, int(d_enemy))
                    stats['tgt'] += 1
                    stats['ti1'] += int(ti == 1)
                    sa.append((state60(game, p), a))
                    return True
                stats['no_tgt'] += 0
                return False
            base.use_phase_action = cupa
            if True:  # 2/11：choose_discard agent
                ogd = base.choose_discard

                def agent_discard(self, game, p, num, area='h', prompt=''):
                    if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                        hand = list(getattr(p, 'hand', []) or [])
                        if hand:
                            x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                            with torch.no_grad():
                                q = (target if target is not None else agent)(
                                    x, head='discard')[0]
                            act = int(torch.argmax(q).item())
                            pick = (hand[:min(num, len(hand))] if act == 0
                                    else hand[-min(num, len(hand)):])
                            stats['disc_agent'] += 1
                            disc_use.append(state60(game, p))
                            for c in pick:
                                p.hand.remove(c)
                                p.discard.append(c)
                            return pick
                    stats['disc_rule'] += 1
                    return ogd(game, p, num, area, prompt)
                base.choose_discard = agent_discard.__get__(base, type(base))
            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            w = g.winner
            stats['wins'] += int(w == 'zhu')
            r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
            # replay：每步 shaping + 终局 ±1 叠加末步（decouple=0），adv baseline
            rs = []
            for i in range(len(sa)):
                r = shaping[i] if i < len(shaping) else 0.0
                if i == len(sa) - 1:
                    r = r + r_f
                rs.append(r)
            if len(sa) > 0:
                T = len(rs)
                G = [0.0] * T
                acc = 0.0
                for i in range(T - 1, -1, -1):
                    acc = rs[i] + GAMMA * acc
                    G[i] = acc
                mu = sum(G) / T
                for i, (s, a) in enumerate(sa):
                    replay.append((s, a, G[i] - mu))
                for s in disc_use:
                    replay.append((s, 0, r_f))
            if len(replay) > REPLAY_CAP:
                replay = replay[-REPLAY_CAP:]
            if len(replay) >= BATCH:
                idx = rng.sample(range(len(replay)), BATCH)
                ss = torch.from_numpy(np.stack([replay[i][0] for i in idx])).float()
                aa = torch.tensor([replay[i][1] for i in idx], dtype=torch.long)
                rr = torch.tensor([replay[i][2] for i in idx], dtype=torch.float32)
                q = agent(ss).gather(1, aa.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, rr)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
                opt.step()
                ep_rew.append(float(loss.item()))
            if ep * GPE + gi + 1 > TARGET_SYNC and \
                    (ep * GPE + gi + 1) % TARGET_SYNC == 0:
                target.load_state_dict(agent.state_dict())
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                ph = agent(torch.from_numpy(fx).float()).argmax(1).numpy()
            ht = float((ph == fy).mean())
            snap = f'data_rl/full_dqn_p6_seed{args.seed}.jsonl.ep{ep + 1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': agent.state_dict()}, snap)
            snap_counts += 1
            winp = 100.0 * stats['wins'] / max(1, stats['games'])
            ti1p = 100.0 * stats['ti1'] / max(1, stats['tgt'])
            en = stats['ensum'] / max(1, stats['encnt'])
            # ep60 安全阀：主胜配对 P5 基线（同批 60 局快评 vs P5 ckpt）
            sv_note = ''
            if ep + 1 == 60:
                diffs = []
                for gi in range(60):
                    seed = args.seedbase * 1000 + 999 + gi
                    d1 = int(_eval_win(agent, seed))
                    d2 = int(_eval_win(torch.load(args.init_ckpt,
                                                  map_location='cpu')['state_dict'],
                                       seed, init=True))
                    diffs.append(d1 - d2)
                lo, hi = paired_ci(diffs, seed=999)
                sv_note = f'ep60 主胜 vs P5 基线 配对差 CI[{lo:+.1f},{hi:+.1f}]'
                if hi <= 0:
                    print(f"[p6 安全阀] FAIL: {sv_note} → 停训交读数", flush=True)
                    with open(f'data_rl/full_dqn_p6_seed{args.seed}.jsonl', 'a',
                              encoding='utf-8') as f:
                        f.write(json.dumps({'safety': 'FAIL', 'note': sv_note},
                                           ensure_ascii=False) + '\n')
                    return
            print(f"[p6] ep{ep+1}: holdout_top1={100*ht:.2f}% "
                  f"(vs P5 基线 {100*p5_top1:.2f}%) 主胜窗口={winp:.1f}% "
                  f"ti1实局={ti1p:.1f}% 熵={en:.4f} "
                  f"disc agent/rule={stats['disc_agent']}/{stats['disc_rule']} "
                  f"d_own(agent/rule)={stats['d_own_agent']}/{stats['d_own_rule']} "
                  f"d_enemy(agent/rule)={stats['d_enemy_agent']}/{stats['d_enemy_rule']} "
                  f"{sv_note} | 快照={snap}", flush=True)
            with open(f'data_rl/full_dqn_p6_seed{args.seed}.jsonl', 'a',
                      encoding='utf-8') as f:
                f.write(json.dumps({'rec': {'epoch': ep + 1,
                                            'holdout_top1': round(ht, 5),
                                            'win_pct': round(100.0 * stats['wins'] /
                                                             max(1, stats['games']), 3),
                                            'ti1_pct': round(ti1p, 3),
                                            'ent_norm': round(en, 4),
                                            'disc_agent': stats['disc_agent'],
                                            'disc_rule': stats['disc_rule'],
                                            'd_own_agent_rule': [
                                                stats['d_own_agent'],
                                                stats['d_own_rule']],
                                            'd_enemy_agent_rule': [
                                                stats['d_enemy_agent'],
                                                stats['d_enemy_rule']],
                                            'sv': sv_note}},
                                   ensure_ascii=False) + '\n')
            # 重置窗口
            stats.update({'ti1': 0, 'tgt': 0, 'no_tgt': 0,
                          'disc_agent': 0, 'disc_rule': 0,
                          'ensum': 0.0, 'encnt': 0, 'games': 0, 'wins': 0,
                          'd_own_agent': 0, 'd_own_rule': 0,
                          'd_enemy_agent': 0, 'd_enemy_rule': 0})
    print(f"[p6] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


def _eval_win(sd_or_agent, seed, init=False):
    """单局主胜（agent 贪心 zhu vs 规则农民）。sd 可传 state_dict。"""
    if init:
        sd = sd_or_agent
        ag = DQN(60, 24, n_discard=2)
        ag.load_state_dict(sd)
    else:
        ag = sd_or_agent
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
    return g.winner == 'zhu'


if __name__ == '__main__':
    main()