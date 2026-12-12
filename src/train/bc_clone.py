# -*- coding: utf-8 -*-
"""B：行为克隆阳性对照（2026-11-12 用户裁定 A/B 并行 B 支）。

网络 22,796 参、120×25 局、双 seed、状态编码、数据、快照全部与现档相同；
唯一变量 = 学习目标换成蒸馏 c 格（规则出牌 + tgs0 目标）的行为标签。
判据（跑前冻结）：mask 后策略熵显著收缩 + holdout 行为准确率；
不是主胜、不是 vs ε。

行为标签采集（零训练，用 c 格：规则主公主掌 + tgs0 目标）：
  规则 AI 出牌阶段每次 use_card → 记录 (state_vec, 动作 id=手牌去重索引或 PASS)。
  生成监督数据集 (x, label)。然后用 22,796 参网络做行为克隆监督训练
  （与健全性检验同构：合成标签 holdout acc 99.79% 已证监督通路健全）。

分叉：B 熵能压 → 后续主攻 RL 信号结构；B 压不动 → 先查训练实现/状态编码。

输出（逐代落盘）：mask 后策略熵、holdout 行为 top-1 准确率、权重快照。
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


def collect_c_labels(epochs_data, seedbase, per_ep=600):
    """采集 c 格行为标签：(state_vec, action_id)。
    action_id ∈ [0, len(valid_cards)) 打该牌，或 N_ACTIONS-1=PASS。
    state_vec = 主公出牌阶段特征。"""
    xs, labels = [], []
    for gi in range(per_ep):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cact(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                hand = list(getattr(p, 'hand', []) or [])
                seen = {}
                for c in hand:
                    seen.setdefault(c.name, c)
                cards = list(seen.values())
                if cards:
                    x = state_vec(game, p)
                    for idx, c in enumerate(cards):
                        tgs = _lt(game, p, c)
                        if tgs:
                            xs.append(x.copy()); labels.append(idx)
                            try:
                                game.use_card(p, c, [tgs[0]])
                                return True
                            except Exception:
                                pass
                    # 全部失败或无可打 → PASS
                    xs.append(x.copy()); labels.append(N_ACTIONS - 1)
            return og(game, p)

        base.use_phase_action = cact
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return xs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--dataset_n', type=int, default=18000)
    ap.add_argument('--out', default='data_rl/bc_clone.jsonl')
    args = ap.parse_args()

    # 采集标签（同 c 格语义；批大小 args.dataset_n）
    xs, labels = collect_c_labels(1, args.seedbase, per_ep=min(2000, args.dataset_n))
    # 若不足则再采
    while len(xs) < args.dataset_n:
        xs2, lab2 = collect_c_labels(1, args.seedbase + 9999, per_ep=2000)
        xs.extend(xs2); labels.extend(lab2)
    xs = np.stack(xs)[:args.dataset_n]
    labels = np.array(labels[:args.dataset_n], dtype=np.int64)
    print(f"[bc-clone] 标签集 n={len(xs)}（state 36维, 动作∈[0,{N_ACTIONS-1}]）", flush=True)

    # 训练/验证切分
    n = len(xs)
    perm = np.random.RandomState(args.seed).permutation(n)
    n_tr = int(n * 0.85)
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]
    net = DQN(36, N_ACTIONS)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    w0 = {k: v.clone() for k, v in net.state_dict().items()}
    theta0 = math.sqrt(sum(float((v ** 2).sum()) for v in w0.values()))

    def eval_acc(idxs):
        # 按 batch 算 top-1 一致率（对全部 12 类，非只合法）
        correct = 0
        for i0 in range(0, len(idxs), 256):
            ii = idxs[i0:i0 + 256]
            xb = torch.from_numpy(xs[ii]).float()
            with torch.no_grad():
                q = net(xb)
                pred = torch.argmax(q, dim=1).numpy()
            correct += int((pred == labels[ii]).sum())
        return 100 * correct / max(1, len(idxs))

    # 熵：mask 后合法集（固定 6 槽近似 + PASS，同现有诊断口径）
    def ent_mask():
        xb = torch.randn(256, 36) * 0.5
        with torch.no_grad():
            q = net(xb)
        legal = torch.cat([q[:, :6], q[:, N_ACTIONS - 1:N_ACTIONS]], dim=1)
        p = torch.softmax(legal, dim=1)
        return float((-p * torch.log(p + 1e-12)).sum(1).mean().item())

    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': {'script': 'bc_clone.py', 'seed': args.seed,
                                      'seedbase': args.seedbase,
                                      'dataset_n': n, 'n_params': 22796}},
                            ensure_ascii=False) + '\n')
        last_w = w0
        for ep in range(args.epochs):
            rng = np.random.RandomState(args.seed + ep)
            order = rng.permutation(n_tr)
            ep_loss = 0.0
            for i0 in range(0, n_tr, args.batch):
                ii = order[i0:i0 + args.batch]
                xb = torch.from_numpy(xs[tr_idx[ii]]).float()
                yb = torch.from_numpy(labels[tr_idx[ii]])
                q = net(xb)
                loss = F.cross_entropy(q, yb)
                opt.zero_grad(); loss.backward(); opt.step()
                ep_loss += float(loss.item())
            if (ep + 1) % 20 == 0:
                acc_tr = eval_acc(tr_idx[np.random.RandomState(ep).permutation(n_tr)[:2000]])
                acc_va = eval_acc(va_idx)
                ent = ent_mask()
                dtheta = math.sqrt(sum(float(((net.state_dict()[k] - last_w[k]) ** 2).sum())
                                       for k in w0))
                abs_d = math.sqrt(sum(float(((net.state_dict()[k] - w0[k]) ** 2).sum())
                                      for k in w0))
                rel = abs_d / max(theta0, 1e-12)
                rec = {'epoch': ep + 1, 'loss': round(ep_loss / max(1, n_tr // args.batch), 4),
                       'acc_va': round(acc_va, 2), 'acc_tr_sample': round(acc_tr, 2),
                       'ent_masked': round(ent, 4), 'rel_shift': round(rel, 5)}
                fo.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
                print(f"[bc-clone] ep{ep+1}: loss={rec['loss']} acc_va={acc_va:.1f}% "
                      f"acc_tr={acc_tr:.1f}% ent_masked={ent:.4f} relΔθ={rel:.4f}", flush=True)
                last_w = dict(net.state_dict())
    # 快照
    torch.save({'epoch': args.epochs, 'state_dict': net.state_dict()},
               args.out + '.final.pt')
    print(f"[bc-clone] 完成 {args.out}；最终快照 {args.out}.final.pt", flush=True)


if __name__ == '__main__':
    main()