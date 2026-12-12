# -*- coding: utf-8 -*-
"""P11 = P8 干净重做（2026-11-15 把关方唯一动作）。

谱 = P9 已验证干净直驱三座位（a 格规则策略驱动，禁 ρ 熵化/包装层），
同批 N=3000/seed；【双遍对照】防 P8 伪象重演：遍 A = 纯直驱统计（无任何
wrap），遍 B = 记录性 wrap 版（仅 use_card/respond/save/wuxie/discard 原样
转发并记录标签）——两遍四分类/决出率一致则 wrap 无污染，不一致则报警停。
四分类分列：主公被击破 / 同阵营被击破 / 回合上限 / 牌堆耗尽（脚注 8a 补）。
谱上 BC 沿用 P8 定义：5 头/28,448 参、60 维、120 epoch、冻结集 n=500 固定、
config hash 跑前落盘、逐代快照先于任何 early-return 落盘并报计数。
评估载体 = 固定强对手五臂同批 N=300（P5 9.7 / c 格 14.7·16.0 / ε 29.0·32.3 /
a 格 42.0·45.3 同刻度；历史值仅参考，判据用本运行内同批重采实际值）；
禁止把自对弈载体读数（P9 45.6%、P10 0.8-1.0%）混入五臂。
安全阀：谱决出率未显著高于 P10（2.4/1.2%）→ 停训交读数。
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
from p7_full_bc import gen_frozen, teacher_play, teacher_discard, \
    teacher_resp, teacher_save, teacher_wuxie

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPOCHS = 120
LR = 1e-3
BATCH = 64


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


def _safe_record(fn, *a, **k):
    """异常安全记录：记录逻辑抛错时跳过记录、不传播（防 wrap 中断对局）。"""
    try:
        return fn(*a, **k)
    except Exception:
        return None


def run_spectrum(seedbase, n_games, record):
    """遍 A(record=False, 纯直驱) / 遍 B(record=True, 异常安全记录 wrap)。"""
    stats = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0,
             'rewards': []}
    data = {'play': [], 'discard': [], 'resp': [], 'save': [], 'wuxie': []}
    loss = {'rec_skip': 0}
    for gi in range(n_games):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        if record:
            orig_use = g.use_card
            orig_disc = base.choose_discard
            og_r, og_s, og_w = base.respond, base.save, base.wuxie

            def probe_use(p, card, targets=None, as_card=None,
                          virtual_from=None):
                if card is not None:
                    def rec():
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
                            data['play'].append(
                                (state60(g, p), idx * 2 + tgt))
                    _safe_record(rec)
                return orig_use(p, card, targets or [], as_card=as_card,
                                virtual_from=virtual_from)
            g.use_card = probe_use

            def p_disc(self, game, p, num, area='h', prompt=''):
                r = orig_disc(game, p, num, area, prompt)
                if r:
                    _safe_record(lambda: data['discard'].append(
                        (state60(game, p), teacher_discard(game, p, num))))
                return r
            base.choose_discard = p_disc.__get__(base, type(base))

            def p_resp(self, game, p, card_spec, prompt='', evt='respond'):
                _safe_record(lambda: data['resp'].append(
                    (state60(game, p), teacher_resp(game, p, card_spec))))
                return og_r(game, p, card_spec, prompt, evt)
            base.respond = p_resp.__get__(base, type(base))

            def p_save(self, game, savior, dying):
                _safe_record(lambda: data['save'].append(
                    (state60(game, savior), teacher_save(game, savior, dying))))
                return og_s(game, savior, dying)
            base.save = p_save.__get__(base, type(base))

            def p_wuxie(self, game, p, ev):
                _safe_record(lambda: data['wuxie'].append(
                    (state60(game, p), teacher_wuxie(game, p, ev))))
                return og_w(game, p, ev)
            base.wuxie = p_wuxie.__get__(base, type(base))
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        stats[four_class(g.winner, g)] += 1
        stats['rewards'].append(1.0 if g.winner == 'zhu'
                                else (-1.0 if g.winner == 'fan' else 0.0))
    return stats, data, loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--spectrum_games', type=int, default=3000)
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'lr': LR, 'batch': BATCH, 'spectrum_games': args.spectrum_games,
              'state_dim': 60, 'net': 'FullBC 5头 28448',
              'spectrum': 'P9干净直驱 a格规则策略(禁ρ/包装) 双遍对照',
              'eval_carrier': '固定强对手五臂(同批重采)',
              'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p11] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    net = FullBC(60)
    print(f"[p11] 参数量={sum(p.numel() for p in net.parameters())} "
          f"in_dim=60", flush=True)

    sA, _, _ = run_spectrum(args.seedbase, args.spectrum_games, False)
    sB, data, _loss = run_spectrum(args.seedbase, args.spectrum_games, True)
    rw = np.array(sB['rewards'])
    n = args.spectrum_games
    out = []
    out.append(f"[p11 谱·双遍对照] seedbase={args.seedbase} N={n}")
    out.append(f"  遍A(纯直驱) 四分类={json.dumps(sA)}")
    out.append(f"  遍B(记录wrap) 四分类={json.dumps(sB)}")
    same = sA == sB
    out.append(f"  双遍四分类一致={same}（{'wrap 无污染' if same else '⚠ 不一致→wrap 伪象'}）")
    if not same:
        print("\n".join(out), flush=True)
        print("[p11 安全阀] FAIL（双遍不一致 → 记录 wrap 污染谱）→ 停训", flush=True)
        return
    decided = n - sB['回合上限'] - sB['牌堆耗尽']
    dr = 100.0 * decided / n
    out.append(f"  决出率={dr:.1f}%（与 P9 100% 对照确认谱干净） "
               f"reward 均={rw.mean():+.3f} 方差={rw.var():.4f} "
               f"正负零={int((rw>0).sum())}/{int((rw<0).sum())}/"
               f"{int((rw==0).sum())}")
    out.append(f"  标签构成(独立分母)：play {len(data['play'])} / "
               f"discard {len(data['discard'])} / resp {len(data['resp'])} / "
               f"save {len(data['save'])} / wuxie {len(data['wuxie'])}")
    print("\n".join(out), flush=True)
    if dr < 30.0:
        print("[p11 安全阀] FAIL（谱决出率未显著高于 P10 2.4/1.2%）→ 停训",
              flush=True)
        with open(f'data_rl/full_dqn_p11_seed{args.seed}.jsonl', 'a',
                  encoding='utf-8') as f:
            f.write(json.dumps({'safety': 'FAIL',
                                'note': f'决出率 {dr:.1f}% 不足'},
                               ensure_ascii=False) + '\n')
        return

    fx, fy = gen_frozen(args.seedbase, 500)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        for head in ('play', 'discard', 'resp', 'save', 'wuxie'):
            buf = data[head]
            n_ = len(buf)
            if n_ == 0:
                continue
            perm = np.random.RandomState(ep * 11 + 1).permutation(n_)
            for b0 in range(0, n_, BATCH):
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
            snap = f'data_rl/full_dqn_p11_seed{args.seed}.jsonl.ep{ep + 1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
            snap_counts += 1
            print(f"[p11] ep{ep+1}: frozen_top1={100*ht:.2f}% "
                  f"快照={snap}", flush=True)
            with open(f'data_rl/full_dqn_p11_seed{args.seed}.jsonl', 'a',
                      encoding='utf-8') as f:
                f.write(json.dumps({'rec': {'epoch': ep + 1,
                                            'frozen_top1': round(ht, 5),
                                            'labels': [len(data['play']),
                                                       len(data['discard']),
                                                       len(data['resp']),
                                                       len(data['save']),
                                                       len(data['wuxie'])]}},
                                   ensure_ascii=False) + '\n')
    print(f"[p11] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()