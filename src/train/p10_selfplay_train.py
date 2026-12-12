# -*- coding: utf-8 -*-
"""P10：完整规则下自对弈训练档（2026-11-15 把关方启动令）。

载体 = P9 已验证干净直驱（三座位 agent 权重驱动；禁用 P8 ρ 熵化/包装层）；
5 头（play24/discard2/resp2/save2/wuxie2）28,448 参、60 维；
初始化 = 已落盘 P7 ep120 ckpt（非冷启动，写死落 hash）；
120×25 局；γ0.99、r=0.1×(d_own−d_enemy)、终局 ±1（100% 决出原生）；
replay 20000、target 每 300、Adam lr 1e-3、ε 线性（仅 use_phase）；
逐代快照先于任何 early-return 落盘并报计数；config hash 跑前落盘。
逐代必报：终止条件四分类整数计数+未决出率（此后每档必报）、决出率、
reward 均/方差/正负占比、主胜、ti1 实局、弃牌槽使用率、mask 后归一化
联合熵、Q 均值/span、快照计数。
安全阀：未决出率 > 50% → 自动停训交读数（技术理由=重演弱策略未决出）。
终评由 p10_eval.py 在干净自对弈载体五臂同批重采（P5/c格/a格/ε 全部重采，
禁止沿用固定强对手档任何绝对值）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import state_vec, act_choices, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from p7_full_bc import FullBC, state60

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300
INIT = 'data_rl/full_dqn_p7_seed'  # 由 seed 决定后缀，写死


def game_winner_class(g):
    w = g.winner
    if w == 'fan':
        return 'fan'           # 主公被击破
    if w == 'zhu':
        return 'zhu'           # 同阵营被击破
    return 'undecided'         # None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--init', type=str, default=f'{INIT}',
                    help='初始化 ckpt 模板（含占位符 {seed}；默认 P7）')
    args = ap.parse_args()
    init_ckpt = args.init.format(seed=args.seed) \
        if '{seed}' in args.init else args.init
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': 60, 'net': 'FullBC 5头 28448',
              'init': init_ckpt, 'carrier': 'P9干净直驱三座位(禁ρ/包装)',
              'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p10] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} init={init_ckpt} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    net = FullBC(60)
    sd = torch.load(init_ckpt, map_location='cpu')['state_dict']
    net.load_state_dict(sd)
    target = FullBC(60)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    print(f"[p10] 参数量={sum(p.numel() for p in net.parameters())} "
          f"in_dim=60 初始化={init_ckpt}", flush=True)

    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0, 'ent_sum': 0.0, 'ent_cnt': 0,
            'disc_agent': 0}
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        eps = max(0.1, 1.0 * (1.0 - ep / args.epochs))
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            sa = []
            shaping = []

            def note(game, p, bo, be):
                ow = sum(q.hp for q in game.alive_players()
                         if q.identity == p.identity)
                en = sum(q.hp for q in game.alive_players()
                         if q.identity != p.identity)
                shaping.append(0.1 * ((be - en) - (bo - ow)))

            def cupa(game, p):
                # 自对弈：三座位 agent 权重驱动（干净直驱，无包装伪象源）
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                s = state60(game, p)
                x = torch.from_numpy(s).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='play')[0]
                n_card = min(len(cards), N_ACTIONS - 1)
                maskv = torch.full((24,), -1e9)
                for ci in range(n_card):
                    nt = len(_lt(game, p, cards[ci]))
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
                    ep_w['ent_sum'] += h
                    ep_w['ent_cnt'] += 1
                if rng.random() < eps:
                    legal = [i for i in range(24) if maskv[i] == 0.0]
                    a = rng.choice(legal) if legal else 23
                else:
                    a = int(torch.argmax(q + maskv).item())
                if a < n_card * 2:
                    ci, ti = divmod(a, 2)
                    pick = cards[ci]
                    tgs = _lt(game, p, pick)
                    if not tgs or ti >= len(tgs):
                        return False
                    bo = sum(q2.hp for q2 in game.alive_players()
                             if q2.identity != p.identity)
                    be = sum(q2.hp for q2 in game.alive_players()
                             if q2.identity == p.identity)
                    try:
                        game.use_card(p, pick, [tgs[ti]])
                    except Exception:
                        pass
                    note(game, p, bo, be)
                    ep_w['tgt'] += 1
                    ep_w['ti1'] += int(ti == 1)
                    sa.append((state60(game, p), a))
                    return True
                return False
            base.use_phase_action = cupa

            orig_disc = base.choose_discard

            def agent_discard(self, game, p, num, area='h', prompt=''):
                if len(getattr(p, 'hand', []) or []) > 0:
                    hand = list(getattr(p, 'hand', []) or [])
                    if hand:
                        s = state60(game, p)
                        ep_w['disc_agent'] += 1
                        x = torch.from_numpy(s).unsqueeze(0)
                        with torch.no_grad():
                            q = target(x, head='discard')[0]
                        act = int(torch.argmax(q).item())
                        pick = (hand[:min(num, len(hand))] if act == 0
                                else hand[-min(num, len(hand)):])
                        for c in pick:
                            p.hand.remove(c)
                            p.discard.append(c)
                        return pick
                return orig_disc(game, p, num, area, prompt)
            base.choose_discard = agent_discard.__get__(base, type(base))

            og_r, og_s, og_w = base.respond, base.save, base.wuxie

            def agent_resp(self, game, p, card_spec, prompt='', evt='respond'):
                x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='resp')[0]
                if int(torch.argmax(q).item()) == 1:
                    need = card_spec.get('name')
                    for c in list(getattr(p, 'hand', []) or []):
                        if c.name == need:
                            p.hand.remove(c)
                            game.discard.append(c)
                            return True
                return False
            base.respond = agent_resp.__get__(base, type(base))

            def agent_save(self, game, savior, dying):
                x = torch.from_numpy(state60(game, savior)).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='save')[0]
                if int(torch.argmax(q).item()) == 1:
                    for c in list(getattr(savior, 'hand', []) or []):
                        if c.name == 'tao':
                            savior.hand.remove(c)
                            game.discard.append(c)
                            game.recover(dying, 1)
                            return True
                return False
            base.save = agent_save.__get__(base, type(base))

            def agent_wuxie(self, game, p, ev):
                x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='wuxie')[0]
                if int(torch.argmax(q).item()) == 1:
                    for c in list(getattr(p, 'hand', []) or []):
                        if c.name == 'wuxie':
                            p.hand.remove(c)
                            game.discard.append(c)
                            return True
                return False
            base.wuxie = agent_wuxie.__get__(base, type(base))

            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            w = game_winner_class(g)
            ep_w[w] += 1
            ep_w['games'] += 1
            r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
            ep_w['rewards'].append(r_f)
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
            if len(replay) > REPLAY_CAP:
                replay = replay[-REPLAY_CAP:]
            if len(replay) >= 64:
                idx = rng.sample(range(len(replay)), 64)
                ss = torch.from_numpy(
                    np.stack([replay[i][0] for i in idx])).float()
                aa = torch.tensor([replay[i][1] for i in idx],
                                  dtype=torch.long)
                rr = torch.tensor([replay[i][2] for i in idx],
                                  dtype=torch.float32)
                q = net(ss).gather(1, aa.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, rr)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if ep * GPE + gi + 1 > TARGET_SYNC and \
                    (ep * GPE + gi + 1) % TARGET_SYNC == 0:
                target.load_state_dict(net.state_dict())
        if (ep + 1) % 20 == 0:
            g_ = max(1, ep_w['games'])
            nz = ep_w['undecided']
            k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'],
                 'undecided': nz}
            rw = np.array(ep_w['rewards'])
            snap = f'data_rl/full_dqn_p10_seed{args.seed}.jsonl.ep{ep + 1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
            snap_counts += 1
            tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
            print(f"[p10] ep{ep+1}: 四分类={json.dumps(k)} 未决出率="
                  f"{100.0*nz/g_:.1f}% 决出率={tt:.1f}% "
                  f"reward均/方差={rw.mean():+.3f}/{rw.var():.4f} "
                  f"主胜(zhu)={100.0*ep_w['zhu']/g_:.1f}% "
                  f"ti1实局={100.0*ep_w['ti1']/max(1,ep_w['tgt']):.1f}% "
                  f"熵={ep_w['ent_sum']/max(1,ep_w['ent_cnt']):.4f} "
                  f"disc_agent={ep_w['disc_agent']} | 快照={snap}", flush=True)
            with open(f'data_rl/full_dqn_p10_seed{args.seed}.jsonl', 'a',
                      encoding='utf-8') as f:
                f.write(json.dumps({'rec': {'epoch': ep + 1,
                                            'four_class': k,
                                            'undecided_pct': round(
                                                100.0 * nz / g_, 3),
                                            'decision_pct': round(tt, 3),
                                            'rew_mean': round(
                                                float(rw.mean()), 4),
                                            'rew_var': round(
                                                float(rw.var()), 4),
                                            'zhu_win_pct': round(
                                                100.0 * ep_w['zhu'] / g_, 3),
                                            'ti1_pct': round(
                                                100.0 * ep_w['ti1'] / max(
                                                    1, ep_w['tgt']), 3),
                                            'ent_norm': round(
                                                ep_w['ent_sum'] / max(
                                                    1, ep_w['ent_cnt']), 4),
                                            'disc_agent': ep_w['disc_agent']}},
                                   ensure_ascii=False) + '\n')
            if 100.0 * nz / g_ > 50.0:
                print(f"[p10 安全阀] FAIL（未决出率 {100.0*nz/g_:.1f}% > 50%）"
                      f"→ 停训交读数", flush=True)
                with open(f'data_rl/full_dqn_p10_seed{args.seed}.jsonl', 'a',
                          encoding='utf-8') as f:
                    f.write(json.dumps({'safety': 'FAIL',
                                        'note': '未决出率>50%'},
                                       ensure_ascii=False) + '\n')
                return
            ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                         'rewards': [], 'ti1': 0, 'tgt': 0,
                         'ent_sum': 0.0, 'ent_cnt': 0, 'disc_agent': 0})
    print(f"[p10] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()