# -*- coding: utf-8 -*-
"""方案 D：二分法直接解 pass_bias（不训练）。

原理：决策 = 过牌 ⟺ 最好合法牌 Q < pass Q（pass Q 恒定 = q_head([SELF]) + pass_bias）。
单标量给分界线高度，状态相关性由牌的 Q 提供。

步骤：
1. v5 权重打 30 局，采集 ~1000 决策点 (qp_raw, qc_max) = (pass 原始 Q, 最好合法牌 Q)
2. 二分找 b 使 argmax 口径过牌率 = 教师不出率（31%）
3. qnet.pass_bias = b，冻结
4. 验证：过牌率 31%±5pt / card-only 30%（q_head 未动） / ρ 1.00

用法: python src/train/calib_pass_bias.py --out data_rl/pass_warmup.pt
"""
import argparse
import os
import random
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def collect_pairs(qnet, tok, vocab, games=30, seed0=101):
    """打 games 局，采集每决策点的 (pass 原始 Q, 最好合法牌 Q)。"""
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from engine.shared_legal import compute_legal_mask
    from src.train.sg2_train import _snapshot, _enc, IdentityStrat

    pairs = []
    for i in range(games):
        rng = random.Random(seed0 * 1000 + i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')

        class Probe:
            def __init__(self, b_):
                self.b_ = b_
                self._phase_active = False

            def __getattr__(self, name):
                return getattr(self.b_, name)

            def use_phase_action(self, game, p):
                was_active = self._phase_active
                r = self.b_.use_phase_action(game, p)
                self._phase_active = not r
                if p.identity != 'zhu':
                    return r
                if was_active:
                    return r   # 非阶段首决策，跳过
                rec = _snapshot(game, p)
                st = rec['state']
                hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                                str(c.get('suit') or ''),
                                                                str(c.get('name'))))
                e = _enc(rec, tok, vocab, 'cpu')
                if e is None or not hand_sorted:
                    return r
                legal = compute_legal_mask(game, p, hand_sorted)
                t, m, hp = e
                with torch.no_grad():
                    q = qnet(t, m, hp)[0]   # 25 维
                qp_raw = (q[24] - qnet.pass_bias).item()
                legal_qs = [q[j].item() for j in range(min(len(legal), 24))
                            if legal[j] == 1]
                if legal_qs:
                    pairs.append((qp_raw, max(legal_qs)))
                return r

        probe = Probe(base)
        g.strat = probe
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
    return pairs


def bisect_pass_bias(pairs, target=0.31, iters=30):
    """二分找 b：mean((qp+b) > qc) == target（argmax 口径）。"""
    lo_, hi_ = -3.0, 3.0
    for _ in range(iters):
        b = (lo_ + hi_) / 2
        rate = sum(1 for qp, qc in pairs if (qp + b) > qc) / max(1, len(pairs))
        if rate > target:
            hi_ = b
        else:
            lo_ = b
    return (lo_ + hi_) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v5', 'dqn_ep59000.pt'))
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--target', type=float, default=0.12,
                    help='阶段首决策过牌率（空过率）目标；v5 基线≈12%，非决策口径31%')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'pass_warmup.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet

    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()
    qnet.pass_bias.data = torch.zeros(1)   # 采集口径：bias=0
    tok = Tokenizer(vocab)

    print(f"采集决策点（v5 打 {args.games} 局）...", flush=True)
    pairs = collect_pairs(qnet, tok, vocab, games=args.games)
    print(f"采集 {len(pairs)} 个决策点", flush=True)

    b = bisect_pass_bias(pairs, args.target)
    # 基于 pairs 的 argmax 口径过牌率
    rate_arg = sum(1 for qp, qc in pairs if (qp + b) > qc) / max(1, len(pairs))
    print(f"pass_bias = {b:.4f}  (argmax 过牌率 {100*rate_arg:.1f}% vs 目标 {100*args.target:.0f}%)")

    # 写入并冻结
    qnet.pass_bias.data = torch.tensor([b])
    qnet.eval()
    save = qnet.state_dict()
    torch.save(save, args.out)
    print(f"SAVED {args.out}（pass_bias={b:.4f}）")


if __name__ == '__main__':
    main()