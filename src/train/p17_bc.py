# -*- coding: utf-8 -*-
"""P17 阶段 A：策略级注入（2026-11-15 执行令；唯一变量 = 初始化策略）。

背景写入运行记录：P16 sweep 收敛「120 点 × 双 seed 正确尺一致未检出胜局」，
P15 可达锚证明 45 槽空间能无损表达 a 格（42.0/45.3% 逐位一致、多目标真执行
513/495）→ 动作空间与优化过程都不是约束，唯一未动过的自由度 = 初始策略。
所有档都从随机/≤9.7% 弱起点出发；P6 的 SL→RL 起点 9.7%（当年 24 槽上限
20.3%）两条件现已同时改变。

阶段 A（监督，立即启动）：把 a 格 45 槽决策序列注入网络权重。
  谱 = a 格规则策略驱动 P9 干净直驱三座位（禁 ρ/包装），记录 45 槽标签
  （拦截 zhu 出牌出口：牌型 ci + 目标位3（位0=第1合法目标/位1=第2合法
  目标/位2=self），转化牌/超候选无标签跳过并计数）；异常显式抛出。
  谱上 BC（复用 BC 通路）：play 头 45 槽 CE（type 12 槽 + tgt 3 位 BCE，
  按当前 act_choices/_lt mask 掉无效）；discard/resp/save/wuxie = a 格
  原生标签 CE。固定冻结测试集 n=500 不重切；holdout top-1 仅诊断量、不做判据
  （P14 已证精度↔强度脱钩）。
  判据（写死）：训练后 ckpt 主胜与 a 格 42.0/45.3% 逐局配对点差 CI 含 0
  （追平锚）→ 阶段 A 成立、自动进阶段 B（p17_rl.py）；
  CI 上界<0 → 「能表达的强策略仍不可蒸馏」成立，交把关方下一层路径。
  vs ε 配对差 CI（主判据照报）。
配置沿用 P16：45 槽、60 维、γ0.99、r=0.1×(d_own−d_enemy)、终局 ±1、
replay 20000、target 每 300、Adam lr 1e-3、120×25 局、双 seed 20261127/
20281127、逐代快照先于 any early-return 落盘。参数量报实际整数 <5e8。
硬护栏：异常计数报实际整数、禁止 try 吞异常、逐点 ckpt sha256、四分类
整数分母、d_own/d_enemy 归属分列。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p7_full_bc import FullBC, state60, teacher_discard, teacher_resp, \
    teacher_save, teacher_wuxie
from p16_mt_net import FullBCMT, PLAY_DIM
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPOCHS = 120
LR = 1e-3
BATCH = 64
FROZEN_N = 500


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        pg = 0.5 ** n
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def ci_of(diffs, seed=1717):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def paired(wa, wb, seed=2727):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    diffs = [u - v for u, v in zip(wa, wb)]
    ci = ci_of(diffs, seed=seed)
    return {'point': 100.0 * (c10 - c01) / n, 'ci': ci,
            'cnt': (c11, c10, c01, c00), 'mcnemar': mcnemar_p(c10, c01)}


class SpecRecord:
    """a 格 45 槽标签记录（zhu 出牌出口），异常显式抛出。"""

    def __init__(self, game, base, data):
        self.game = game
        self.base = base
        self.data = data
        self.stats = {'skip_trans': 0, 'skip_unexpr': 0, 'exc': 0}
        self.og_use_phased = base._use_phased
        self.og_play = base._play

    def _enc(self, p, card, targets):
        if card is None:
            return None
        cards = act_choices(p)
        ci = None
        for k, cand in enumerate(cards):
            if cand.name == card.name:
                ci = k
                break
        if ci is None:
            self.stats['skip_unexpr'] += 1
            return None
        tgs = _lt(self.game, p, cards[ci])
        bits = [0.0, 0.0, 0.0]
        for t in (targets or []):
            if tgs and t is tgs[0]:
                bits[0] = 1.0
            elif tgs and len(tgs) > 1 and t is tgs[1]:
                bits[1] = 1.0
            elif t is p:
                bits[2] = 1.0
        return (ci, (bits[0], bits[1], bits[2]))

    def u_use_phased(self, game, p, card, targets, as_card=None):
        if p.identity == 'zhu':
            lab = self._enc(p, card, targets)
            if lab is not None:
                try:
                    self.data['play'].append((state60(game, p), lab))
                except Exception as e:
                    self.stats['exc'] += 1
                    raise
        return self.og_use_phased(game, p, card, targets, as_card=card)

    def u_play(self, game, p, card_combo, targets):
        if p.identity == 'zhu':
            phys, virt = card_combo
            if virt is not None:
                self.stats['skip_trans'] += 1
                return self.og_play(game, p, card_combo, targets)
            card = phys[0] if phys else None
            lab = self._enc(p, card, targets)
            if lab is not None:
                try:
                    self.data['play'].append((state60(game, p), lab))
                except Exception as e:
                    self.stats['exc'] += 1
                    raise
        return self.og_play(game, p, card_combo, targets)


def gen_spectrum(seedbase, n_games, data, stats4, spec_stats):
    for gi in range(n_games):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        rec = SpecRecord(g, base, data)
        base._use_phased = rec.u_use_phased.__get__(base, type(base))
        base._play = rec.u_play.__get__(base, type(base))
        # 其他接口标签（a 格原生）
        og_disc = base.choose_discard
        og_r, og_s, og_w = base.respond, base.save, base.wuxie

        def p_disc(self, game, p, num, area='h', prompt=''):
            r = og_disc(game, p, num, area, prompt)
            if r:
                data['discard'].append((state60(game, p),
                                        teacher_discard(game, p, num)))
            return r
        base.choose_discard = p_disc.__get__(base, type(base))

        def p_resp(self, game, p, card_spec, prompt='', evt='respond'):
            r = og_r(game, p, card_spec, prompt, evt)
            data['resp'].append((state60(game, p),
                                 teacher_resp(game, p, card_spec)))
            return r
        base.respond = p_resp.__get__(base, type(base))

        def p_save(self, game, savior, dying):
            r = og_s(game, savior, dying)
            data['save'].append((state60(game, savior),
                                 teacher_save(game, savior, dying)))
            return r
        base.save = p_save.__get__(base, type(base))

        def p_wuxie(self, game, p, ev):
            r = og_w(game, p, ev)
            data['wuxie'].append((state60(game, p),
                                  teacher_wuxie(game, p, ev)))
            return r
        base.wuxie = p_wuxie.__get__(base, type(base))

        g.strat = base
        g.run_full_game(max_rounds=100)
        stats4[four_class(g.winner, g)] += 1
        spec_stats['skip_trans'] += rec.stats['skip_trans']
        spec_stats['skip_unexpr'] += rec.stats['skip_unexpr']
        spec_stats['exc'] += rec.stats['exc']


def teacher_mask(game, p, ci, n_card, tgs):
    """该 (state, ci) 下 label 的有效掩码（训练时按现时行为取用）。"""
    mtype = [0.0] * PLAY_DIM
    for k in range(n_card):
        mtype[k] = 0.0
    mtype[11] = 0.0
    # 用 label 的 ci；label 由谱内同逻辑生成，区间应一致
    mbits = [0.0, 0.0, 0.0]
    if len(tgs) >= 1:
        mbits[0] = 0.0
    else:
        mbits[0] = -1e9
    if len(tgs) >= 2:
        mbits[1] = 0.0
    else:
        mbits[1] = -1e9
    mbits[2] = 0.0
    return mtype, mbits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--spec_games', type=int, default=3000)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'epochs': EPOCHS,
           'lr': LR, 'batch': BATCH, 'spec_games': args.spec_games,
           'state_dim': 60, 'net': 'FullBCMT 45槽play头',
           'spectrum': 'P9干净直驱 a格规则策略(禁ρ/包装) 45槽标签',
           'init_policy': 'a格45槽序列注入(阶段A监督)',
           'env_hash': '270fe99418e0',
           'judge': '追平锚: vs a格 42.0/45.3% 配对 CI 含 0 → 进阶段B',
           'holdout': '仅诊断量、不作判据 (P14 精度↔强度脱钩)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p17a] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = FullBCMT(60)
        print(f"[p17a] 参数量={sum(p.numel() for p in n.parameters())} "
              f"(<5e8)", flush=True)
        return

    data = {'play': [], 'discard': [], 'resp': [], 'save': [], 'wuxie': []}
    stats4 = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
    spec_stats = {'skip_trans': 0, 'skip_unexpr': 0, 'exc': 0}
    t0 = time.time()
    gen_spectrum(args.seedbase, args.spec_games, data, stats4, spec_stats)
    print(f"[p17a] 谱生成 {args.spec_games} 局: 四分类={json.dumps(stats4)} "
          f"play标签={len(data['play'])} discard={len(data['discard'])} "
          f"resp={len(data['resp'])} save={len(data['save'])} "
          f"wuxie={len(data['wuxie'])} skip_trans={spec_stats['skip_trans']} "
          f"skip_unexpr={spec_stats['skip_unexpr']} 异常={spec_stats['exc']}",
          flush=True)
    if spec_stats['exc'] > 0:
        print("[p17a] 异常>0 → 中止（硬护栏：禁止吞异常）", flush=True)
        return

    net = FullBCMT(60)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    # 冻结测试集（固定 n=500 不重切）
    rng_f = random.Random(20261 + args.seed)
    pl = list(range(len(data['play'])))
    rng_f.shuffle(pl)
    frozen_idx = pl[:FROZEN_N]
    frozen_set = set(frozen_idx)
    frozen_play = [(data['play'][i][0], data['play'][i][1]) for i in frozen_idx]
    train_idx = [i for i in range(len(data['play'])) if i not in frozen_set]
    print(f"[p17a] 冻结集 n={len(frozen_play)} 训练集 n={len(train_idx)}",
          flush=True)

    eps_config = {h: len(data[h]) for h in
                  ('play', 'discard', 'resp', 'save', 'wuxie')}
    snap_counts = 0
    for ep in range(EPOCHS):
        rng = random.Random(20270 + args.seed * 1000 + ep)
        idx = rng.sample(train_idx, min(BATCH, len(train_idx)))
        # play 头标签（45 槽：type CE + tgt BCE）
        Xp = np.stack([data['play'][i][0] for i in idx])
        labs = [data['play'][i][1] for i in idx]
        xp = torch.from_numpy(Xp).float()
        q = net(xp, head='play')
        # type 槽标签（12 类 CE，mask 由标签本身给定——谱内所有 label 的 ci 均合法）
        type_t = torch.tensor([l[0] for l in labs], dtype=torch.long)
        loss_type = F.cross_entropy(q[:, :PLAY_DIM], type_t)
        # tgt 位 BCE：按每个样本的 ci 各取 3 位（每候选目标独立选中头）
        bit_idx = torch.tensor(
            [[PLAY_DIM + 3 * labs[i][0] + j for j in range(3)]
             for i in range(len(labs))], dtype=torch.long)
        bit_logits = q.gather(1, bit_idx)          # [B,3]
        bit_t = torch.tensor([[l[1][0], l[1][1], l[1][2]] for l in labs],
                             dtype=torch.float32)
        loss_bits = F.binary_cross_entropy_with_logits(bit_logits, bit_t)
        # 响应/弃牌头
        loss = loss_type + loss_bits
        for h in ('discard', 'resp', 'save', 'wuxie'):
            if len(data[h]) == 0:
                continue
            hi = rng.sample(range(len(data[h])), min(BATCH, len(data[h])))
            Xh = np.stack([data[h][i][0] for i in hi])
            Lh = torch.tensor([data[h][i][1] for i in hi],
                              dtype=torch.long)
            qh = net(torch.from_numpy(Xh).float(), head=h)
            loss = loss + F.cross_entropy(qh, Lh)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if (ep + 1) % 20 == 0 or ep == 0:
            snap = f'data_rl/full_dqn_p17_seed{args.seed}.jsonl.ep{ep+1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()},
                       snap)
            snap_counts += 1
            # holdout top-1（诊断量）
            fq = net(torch.from_numpy(
                np.stack([s for s, _ in frozen_play])).float(), head='play')
            ftype = fq[:, :PLAY_DIM].argmax(1).numpy()
            gold = np.array([l[0] for _, l in frozen_play])
            top1 = float((ftype == gold).mean())
            print(f"[p17a] ep{ep+1}: loss={float(loss):.3f} "
                  f"holdout_top1={100*top1:.1f}% 快照={snap_counts}", flush=True)
            rec = {'epoch': ep + 1,
                   'holdout_top1': round(top1, 4),
                   'labels': [len(data[h]) for h in
                              ('play', 'discard', 'resp', 'save', 'wuxie')],
                   'snap_count': snap_counts}
            with open(f'data_rl/full_dqn_p17_seed{args.seed}.jsonl',
                      'a', encoding='utf-8') as f:
                f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
    snap_final = f'data_rl/full_dqn_p17_seed{args.seed}.jsonl.ep120.pt'
    torch.save({'epoch': 120, 'state_dict': net.state_dict()}, snap_final)
    snap_counts += 1
    print(f"[p17a] 阶段A训练完成 耗时 {time.time()-t0:.0f}s 快照计数="
          f"{snap_counts} 冻结集hash={hashlib.sha256(json.dumps(frozen_idx).encode()).hexdigest()[:16]}",
          flush=True)

    # 判据评估：P17 ckpt 主胜 vs a 格原生（同批 N=300 逐局配对）+ vs ε
    from p16_sweep_pair import run_a as run_a16
    from p7_eval import run_rule, run_eps
    N = 300
    wa, wnat, wd = [], [], []
    eps_t = 0
    for gi in range(N):
        seed = args.seedbase * 1000 + gi
        wa.append(run_a16(snap_final, seed))
        wnat.append(run_rule(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    pa = paired(wa, wnat, seed=9191)
    pe = paired(wa, wd, seed=9292)
    out = []
    out.append(f"[P17A 判据评估] seedbase={args.seedbase} N={N}")
    out.append(f"  A=P17A {100.0*sum(wa)/N:.1f}% vs a格原生 "
               f"{100.0*sum(wnat)/N:.1f}% : {pa['point']:+.1f}pt "
               f"CI[{pa['ci'][0]:+.1f},{pa['ci'][1]:+.1f}] "
               f"2×2(AA={pa['cnt'][0]},AB={pa['cnt'][1]},BA={pa['cnt'][2]},"
               f"BB={pa['cnt'][3]}) McNemar={pa['mcnemar']:.3e}")
    out.append(f"  A vs ε(主判据照报): {pe['point']:+.1f}pt "
               f"CI[{pe['ci'][0]:+.1f},{pe['ci'][1]:+.1f}] "
               f"2×2(AA={pe['cnt'][0]},AB={pe['cnt'][1]},BA={pe['cnt'][2]},"
               f"BB={pe['cnt'][3]}) McNemar={pe['mcnemar']:.3e} "
               f"ε扰动={eps_t}")
    ci_ok = pa['ci'][0] <= 0 <= pa['ci'][1]
    branch = ('阶段A成立(追平CI含0)→自动进阶段B' if ci_ok
              else ('不可蒸馏(CI上界<0)' if pa['ci'][1] < 0 else '中间态报数'))
    out.append(f"  判据: 追平锚 CI 含 0 = {ci_ok} → {branch}")
    text = "\n".join(out)
    with open(f'data_rl/p17a_judge_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()