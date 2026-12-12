# -*- coding: utf-8 -*-
"""探针：测 Q 值的动态范围，判断 tau 调度是否失准。

tau 是绝对温度，但 Q 的尺度取决于 reward 和 gamma。若 Q 极差只有 0.3，
tau=0.45 时 softmax 几乎是均匀分布 —— 相当于随机出牌。
用法：python src/train/probe_qscale.py --ckpt data_rl/sg2_v3/dqn_ep66000.pt --games 3
"""
import argparse
import os
import random
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--games', type=int, default=3)
    args = ap.parse_args()

    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab = D.load_vocab()

    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    dev = torch.device('cpu')
    qnet = QNet(len(vocab)).to(dev)
    qnet.load_state_dict(torch.load(args.ckpt, map_location=dev), strict=False)
    qnet.eval()

    # 抓 Q 极差：包一层 forward
    spreads = []
    orig = qnet.forward

    def patched(tokens, mask, hand_pos, legal_mask=None):
        q = orig(tokens, mask, hand_pos, legal_mask)
        qq = q[q > -1e8]
        if qq.numel() > 1:
            spreads.append(float(qq.max() - qq.min()))
        return q
    qnet.forward = patched

    tok = Tokenizer(vocab)
    buf = ReplayBuffer(8)
    agent = DQNAgent(qnet, tok, vocab, buf, dev, tau=1.0)
    for i in range(args.games):
        rng = random.Random(7000 + i)
        base = RuleAI(rng=rng)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception as e:
            print(f"[err] {type(e).__name__}: {str(e)[:50]}")

    if not spreads:
        print("没抓到 Q 值")
        return
    spreads.sort()
    n = len(spreads)
    mean = sum(spreads) / n
    print(f"决策点 {n} 个")
    print(f"Q 极差  mean {mean:.3f}   median {spreads[n//2]:.3f}   "
          f"p10 {spreads[int(n*0.1)]:.3f}   p90 {spreads[int(n*0.9)]:.3f}")
    for tau in (1.0, 0.6, 0.45, 0.2, 0.1):
        # 均匀分布熵 vs tau 下的熵：比值越接近 1 越像随机
        import math
        ratio = (mean / tau) / 4.0   # 粗略：极差/tau 与候选数的比
        print(f"  tau={tau:<5} 极差/tau = {mean/tau:5.2f}   "
              f"{'≈均匀采样（几乎随机）' if mean/tau < 3 else '有明显偏好'}")


if __name__ == '__main__':
    main()
