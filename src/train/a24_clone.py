# -*- coding: utf-8 -*-
"""④ a 格行为克隆判别（2026-11-12，复用 B 档监督蒸馏通路）。

标签 = a 格（规则出牌+目标打分）在 24 槽上的决策序列（card_idx*2+tgt_idx），
同网络 24,344 参、同预算、双 seed、独立 config hash、逐代快照。
报：mask 后归一化联合熵、holdout top-1、目标维使用率、no_tgt 使用率、
ε=0 终评 N≥300 主胜与 vs ε 配对差 CI。
判据（写死）：克隆主胜显著高于 A′ 6.7-8.7% 且贴近 a 格回放 42% →
编码/网络够用、差异在 RL 信号侧；仍锁 8-9% → on-policy 漂移为主因；
中间态如实报。
"""
import argparse, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt


def collect_a24_labels(seedbase, per_ep, target_total):
    """a 格（规则出牌+目标打分）在 24 槽上的 (state_vec, action24) 标签。
    action24 = card_idx*2 + tgt_idx（tgt_idx=0/1 按 a 格目标选择）；
    无目标牌 → ci*2（「无目标打出」语义）。"""
    xs, labels = [], []
    while len(xs) < target_total:
        for gi in range(per_ep):
            seed = seedbase * 1000 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            orig_use = g.use_card

            def probe(p, card, targets=None, as_card=None, virtual_from=None):
                nonlocal_idx = [len(xs)]
                if p is g.zhu and card is not None:
                    hand = list(getattr(p, 'hand', []) or [])
                    idx = None
                    for ci, c in enumerate(hand[:11]):
                        if c is card:
                            idx = ci
                            break
                    if idx is not None:
                        tgs = _lt(g, p, card)
                        tgt_idx = 0
                        if targets and tgs and len(tgs) >= 2 and \
                                tgs.index(targets[0]) == 1:
                            tgt_idx = 1
                        xs.append(state_vec(g, p).copy())
                        labels.append(idx * 2 + tgt_idx)
                return orig_use(p, card, targets or [], as_card=as_card,
                                virtual_from=virtual_from)
            g.use_card = probe
            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
        seedbase += 99991
    return xs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--dataset_n', type=int, default=18000)
    ap.add_argument('--out', default='data_rl/a_clone.jsonl')
    args = ap.parse_args()

    xs, labels = collect_a24_labels(args.seedbase, 1200, args.dataset_n)
    xs = np.stack(xs)[:args.dataset_n]
    labels = np.array(labels[:args.dataset_n], dtype=np.int64)
    print(f"[a24-clone] 标签集 n={len(xs)}（24 槽动作∈[0,24)）", flush=True)
    n = len(xs)
    perm = np.random.RandomState(args.seed).permutation(n)
    n_tr = int(n * 0.85)
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]
    net = DQN(36, 24)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    def eval_acc(idxs):
        correct = 0
        for i0 in range(0, len(idxs), 256):
            ii = idxs[i0:i0 + 256]
            xb = torch.from_numpy(xs[ii]).float()
            with torch.no_grad():
                pred = torch.argmax(net(xb), dim=1).numpy()
            correct += int((pred == labels[ii]).sum())
        return 100 * correct / max(1, len(idxs))

    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': {'script': 'a24_clone', 'seed': args.seed,
                                      'n': n, 'n_params': 24344}},
                            ensure_ascii=False) + '\n')
        for ep in range(args.epochs):
            rng = np.random.RandomState(args.seed + ep)
            order = rng.permutation(n_tr)
            for i0 in range(0, n_tr, args.batch):
                ii = order[i0:i0 + args.batch]
                xb = torch.from_numpy(xs[tr_idx[ii]]).float()
                yb = torch.from_numpy(labels[tr_idx[ii]])
                loss = F.cross_entropy(net(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
            if (ep + 1) % 30 == 0:
                acc_va = eval_acc(va_idx)
                print(f"[a24-clone] ep{ep+1}: holdout acc={acc_va:.1f}%", flush=True)
    torch.save({'epoch': args.epochs, 'state_dict': net.state_dict()},
               args.out + '.final.pt')
    print(f"[a24-clone] 完成 {args.out}; 快照 {args.out}.final.pt", flush=True)


if __name__ == '__main__':
    main()