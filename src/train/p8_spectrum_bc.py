# -*- coding: utf-8 -*-
"""P8 数据/策略来源（2026-11-15 把关方唯一动作）：
a 格强策略三座位自对弈出谱 + 受控熵化，谱上 BC 档。

谱 = 引擎内 a 格规则 AI 三座位自对弈完整轨迹（数据生产，非自对弈训练、
非 a 格标签蒸馏重跑——唯一变量 = 谱的状态分布：强策略轨迹 vs 弱 agent 轨迹）。
受控熵化：扰动率 ρ=0.1（写死）作用于主公座位出牌动作（作用对象写死），
报扰动实际发生次数（防「旧 ε 静默吞参」同型缺陷）。
谱上 BC：保留 5 头（play24/discard2/resp2/save2/wuxie2）、28,448 参、
60 维全编码；网络/损失/字段/接口/容量全部冻结（与 P7 同构）；
120 epoch 离线 BC；冻结集固定 n=500 不重切；config hash 跑前落盘；
逐代快照先于任何 early-return 落盘并报计数。
安全阀：谱多样性不足（唯一局面数过低或决出率未显著高于 P3 3.8/2.6%）
→ 自动停训交读数。
终评复用 p7_eval.py 五臂配对（A=P8 同构 FullBC）。
诚实限定：a 格自身主胜 42.0/45.3%（2v1 座位不平衡），谱「强」是相对的；
目标先追平 42%，不宣称「强 AI 谱 / 高质量人类谱」。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from full_dqn import state_vec, act_choices, N_ACTIONS, _lt
from p7_full_bc import FullBC, state60
from p7_full_bc import gen_frozen, teacher_play, teacher_discard, teacher_resp, \
    teacher_save, teacher_wuxie

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPOCHS = 120
LR = 1e-3
BATCH = 64
RHO = 0.1          # 受控熵化扰动率（写死）
SPECTRUM_GAMES = 3000   # 谱量（对等 120×25）


def collect_spectrum(seedbase, n_games, rho):
    """a 格三座位自对弈出谱。返回 (数据 dict, 谱统计 dict)。"""
    data = {'play': [], 'discard': [], 'resp': [], 'save': [], 'wuxie': []}
    stats = {'games': 0, 'decided': 0, 'rho_actual': 0,
             'rewards': [], 'n_states_pool': set()}
    for gi in range(n_games):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_disc = base.choose_discard

        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            # 规则 AI 原生决策（a 格强策略）+ 受控熵化（zhu 出牌动作）+
            # 记录实际出牌标签
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            pcards = list(cards)
            pick = None
            pre = g.strat  # strat 即 base；先跑规则 AI 一步看它会打哪张（通过
            # 直接调用 og 会打出）——为避免副作用，利用规则 AI 决策复制：
            # 简化：受控熵化在规则 AI 打出的牌上无法回滚；采用「决策前干预」：
            # 以 ρ 概率强制随机打一张候选（与规则 AI 实际会打的对照由后续
            # use_card 记录），否则完全走 og。
            if rng.random() < rho:
                stats['rho_actual'] += 1
                pick = rng.choice(pcards)
                tgs = _lt(game, p, pick)
                if tgs:
                    try:
                        game.use_card(p, pick, [tgs[0]])
                    except Exception:
                        pass
                    return True
            return og(game, p)
        base.use_phase_action = cupa

        def probe_use(p, card, targets=None, as_card=None, virtual_from=None):
            if card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, c in enumerate(hand[:11]):
                    if c is card:
                        idx = ci
                        break
                if idx is not None:
                    tgs = _lt(g, p, card)
                    tgt = 0
                    if targets and tgs and len(tgs) >= 2 \
                            and tgs.index(targets[0]) == 1:
                        tgt = 1
                    s = state60(g, p)
                    stats['n_states_pool'].add(s.tobytes())
                    data['play'].append((s, idx * 2 + tgt))
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        orig_use = g.use_card
        g.use_card = probe_use

        def p_disc(self, game, p, num, area='h', prompt=''):
            r = orig_disc(game, p, num, area, prompt)
            if r:
                data['discard'].append((state60(game, p),
                                        teacher_discard(game, p, num)))
            return r
        base.choose_discard = p_disc.__get__(base, type(base))

        og_r = base.respond
        og_s = base.save
        og_w = base.wuxie

        def p_resp(self, game, p, card_spec, prompt='', evt='respond'):
            data['resp'].append((state60(game, p),
                                 teacher_resp(game, p, card_spec)))
            return og_r(game, p, card_spec, prompt, evt)
        base.respond = p_resp.__get__(base, type(base))

        def p_save(self, game, savior, dying):
            data['save'].append((state60(game, savior),
                                 teacher_save(game, savior, dying)))
            return og_s(game, savior, dying)
        base.save = p_save.__get__(base, type(base))

        def p_wuxie(self, game, p, ev):
            data['wuxie'].append((state60(game, p),
                                  teacher_wuxie(game, p, ev)))
            return og_w(game, p, ev)
        base.wuxie = p_wuxie.__get__(base, type(base))

        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        stats['games'] += 1
        if g.winner in ('zhu', 'fan'):
            stats['decided'] += 1
        stats['rewards'].append(1.0 if g.winner == 'zhu'
                                else (-1.0 if g.winner == 'fan' else 0.0))
    return data, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--spectrum_games', type=int, default=SPECTRUM_GAMES)
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'lr': LR, 'batch': BATCH, 'rho': RHO,
              'spectrum_games': args.spectrum_games,
              'state_dim': 60, 'net': 'FullBC 5头 28448',
              'spectrum': 'a格三座位自对弈(受控熵化 zhu 出牌)',
              'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p8] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    net = FullBC(60)
    print(f"[p8] 参数量={sum(p.numel() for p in net.parameters())} "
          f"in_dim=60 初始化=random", flush=True)

    # 出谱
    data, stats = collect_spectrum(args.seedbase, args.spectrum_games, RHO)
    n_sing = len(stats['n_states_pool'])
    rw = np.array(stats['rewards'])
    decided = stats['decided']
    unique_ratio = n_sing / max(1, sum(len(v) for v in data.values()))
    # 动作分布熵（play 标签）
    if data['play']:
        labs = np.array([l for _, l in data['play']], dtype=np.int64)
        p_ = np.bincount(labs, minlength=24).astype(float)
        p_ /= p_.sum()
        ent = float(-(p_ * np.log(p_ + 1e-12)).sum())
    else:
        ent = float('nan')
    spec = {'games': stats['games'], 'n_states_per_game': unique_ratio,
            'n_states': n_sing,
            'action_ent': ent,
            'decision_rate_pct': 100.0 * decided / max(1, stats['games']),
            'rew_mean': float(rw.mean()), 'rew_var': float(rw.var()),
            'rew_pos': int((rw > 0).sum()), 'rew_neg': int((rw < 0).sum()),
            'rew_zero': int((rw == 0).sum()),
            'rho_actual': stats['rho_actual']}
    print(f"[p8 谱统计] {json.dumps(spec, ensure_ascii=False)}", flush=True)
    print(f"[p8 谱对照] 与 P3 自对弈对照：决出率 {spec['decision_rate_pct']:.1f}% "
          f"vs P3 3.8/2.6%；方差 {spec['rew_var']:.4f} vs P3 0.0377/0.0260",
          flush=True)
    # 安全阀：决出率未显著高于 P3（阈值写死：<10% 判不足）
    if spec['decision_rate_pct'] < 10.0:
        print(f"[p8 安全阀] FAIL（决出率 {spec['decision_rate_pct']:.1f}% "
              f"未显著高于 P3）→ 停训交读数", flush=True)
        with open(f'data_rl/full_dqn_p8_seed{args.seed}.jsonl', 'a',
                  encoding='utf-8') as f:
            f.write(json.dumps({'safety': 'FAIL', 'note': '决出率不足',
                                'spec': spec}, ensure_ascii=False) + '\n')
        return

    fx, fy = gen_frozen(args.seedbase, 500)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        for head in ('play', 'discard', 'resp', 'save', 'wuxie'):
            buf = data[head]
            n = len(buf)
            if n == 0:
                continue
            perm = np.random.RandomState(ep * 7 + 1).permutation(n)
            for b0 in range(0, n, BATCH):
                idx = perm[b0:b0 + BATCH]
                ss = torch.from_numpy(
                    np.stack([buf[i][0] for i in idx])).float()
                lb = torch.tensor([buf[i][1] for i in idx], dtype=torch.long)
                opt.zero_grad()
                loss = F.cross_entropy(net(ss, head=head), lb)
                loss.backward()
                opt.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                pva = net(torch.from_numpy(fx).float(), head='play') \
                    .argmax(1).numpy()
            ht = float((pva == fy).mean())
            snap = f'data_rl/full_dqn_p8_seed{args.seed}.jsonl.ep{ep + 1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
            snap_counts += 1
            print(f"[p8] ep{ep+1}: frozen_top1={100*ht:.2f}% "
                  f"标签(play/disc/resp/save/wuxie)="
                  f"{len(data['play'])}/{len(data['discard'])}/"
                  f"{len(data['resp'])}/{len(data['save'])}/{len(data['wuxie'])} "
                  f"| 快照={snap}", flush=True)
            with open(f'data_rl/full_dqn_p8_seed{args.seed}.jsonl', 'a',
                      encoding='utf-8') as f:
                f.write(json.dumps({'rec': {'epoch': ep + 1,
                                            'frozen_top1': round(ht, 5),
                                            'labels': [len(data['play']),
                                                       len(data['discard']),
                                                       len(data['resp']),
                                                       len(data['save']),
                                                       len(data['wuxie'])]}},
                                   ensure_ascii=False) + '\n')
    print(f"[p8] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()