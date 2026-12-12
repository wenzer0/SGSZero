# -*- coding: utf-8 -*-
"""离线贪心评估：拿 checkpoint 在 tau≈0（近似 argmax）下打固定局数，出真读数。

训练时 tau=1.0 是高温采样，胜率读数被探索噪声压着，不能当策略水平。
这个脚本把 tau 压到 0.1，得到"部署时会怎样"的数字。

用法：
  python src/train/eval_greedy.py --ckpt data_rl/sg2_v1/dqn_ep40000.pt --games 200
  python src/train/eval_greedy.py --ckpt ... --games 200 --device cuda   # 显存够才用
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def wilson(k, n, z=1.96):
    """胜率的 95% 置信区间（Wilson），论文里报数用它比裸百分比可信。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - r) / d, 100 * (c + r) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--games', type=int, default=200, help='每个池的局数')
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--seed', type=int, default=90000)
    ap.add_argument('--out', default=None, help='结果追加到该 CSV')
    ap.add_argument('--dump-q', default=None,
                    help='Q 预测力记录到该 jsonl（每决策 max_q/second_q/chosen + ep_win）')
    args = ap.parse_args()

    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab = D.load_vocab()

    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat,
                                     RuleAIEps, ReplayBuffer)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    dev = torch.device(args.device)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    sd = torch.load(args.ckpt, map_location=dev)
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    qnet.load_state_dict(sd, strict=False)
    qnet.eval()

    tok = Tokenizer(vocab)
    dummy = ReplayBuffer(8)

    pools = {'r1': '对①(规则原版)', 'r2': '对②(ε0.2)'}
    rows = []
    qdump = []   # (max_q, second_q, chosen_q, round, ep_win, rounds_total)
    if args.dump_q:
        def _collect(qv, chosen_idx, rnd):
            top2 = torch.topk(qv, min(2, qv.numel()))
            mx, second = top2.values.tolist()
            chosen_q = qv[chosen_idx].item() if chosen_idx < qv.numel() else mx
            qdump.append((mx, second, chosen_q, rnd, -1.0, -1))
    print(f"ckpt {os.path.basename(args.ckpt)}  tau={args.tau}  games/pool={args.games}  dev={args.device}")
    for key, label in pools.items():
        agent = DQNAgent(qnet, tok, vocab, dummy, dev, tau=args.tau)
        if args.dump_q and 'qdump' in locals():
            agent.q_hook = _collect
        wins = 0
        rounds_sum = 0
        q_start = len(qdump)
        t0 = time.time()
        for i in range(args.games):
            rng = random.Random(args.seed + i * 7 + (0 if key == 'r1' else 1))
            base = RuleAI(rng=rng)
            opp = base if key == 'r1' else RuleAIEps(base, rng, 0.2)
            agent.opp = opp
            agent.prev = None
            g = DoudizhuGame(rng=rng, strat=opp, mode='normal')
            g.strat = IdentityStrat(agent, opp)
            g.recorder = None
            agent.game = g
            try:
                res = g.run_full_game(max_rounds=100)
            except Exception as e:
                print(f"  [err] {type(e).__name__}: {str(e)[:50]}")
                continue
            if res.get('winner') == 'zhu':
                wins += 1
                epw = 1.0
            else:
                epw = 0.0
            rounds_sum += res.get('rounds', 0)
            if args.dump_q:
                rtot = res.get('rounds', 0)
                for k_ in range(q_start, len(qdump)):
                    qd = qdump[k_]
                    qdump[k_] = (qd[0], qd[1], qd[2], qd[3], epw, rtot)
                q_start = len(qdump)
        n = args.games
        lo, hi = wilson(wins, n)
        el = time.time() - t0
        wr = 100 * wins / max(1, n)
        print(f"{label}: 地主胜率 {wr:.1f}%  (95%CI {lo:.1f}-{hi:.1f})  "
              f"均轮 {rounds_sum/max(1,n):.1f}  {el:.0f}s")
        rows.append((key, wins, n, wr, lo, hi, rounds_sum / max(1, n)))

    if args.dump_q:
        with open(args.dump_q, 'w', encoding='utf-8') as f:
            for mx, sec, cq, rnd, epw, rtot in qdump:
                f.write(json.dumps({'max_q': mx, 'second_q': sec,
                                    'chosen_q': cq, 'round': rnd,
                                    'ep_win': epw, 'rounds_total': rtot}) + "\n")
        print(f"→ Q 记录 {len(qdump)} 条 → {args.dump_q}")

    if args.out:
        new = not os.path.exists(args.out)
        with open(args.out, 'a', encoding='utf-8', newline='') as f:
            if new:
                f.write('time,ckpt,tau,games,pool,wins,wr,ci_lo,ci_hi,avg_rounds\n')
            for key, w, n, wr, lo, hi, ar in rows:
                f.write(f"{time.strftime('%H:%M:%S')},{os.path.basename(args.ckpt)},"
                        f"{args.tau},{n},{key},{w},{wr:.1f},{lo:.1f},{hi:.1f},{ar:.2f}\n")
        print(f"→ 已追加 {args.out}")


if __name__ == '__main__':
    main()
