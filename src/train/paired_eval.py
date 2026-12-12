# -*- coding: utf-8 -*-
"""配对评估（同牌双跑）：以后所有 A/B 对比的标尺。

核心：两个策略各跑各的局是"运气叠加"（噪声 sqrt(2) 倍）；同一副牌双跑，
逐 seed 配对差，精确 ~3 倍（300 对 ≈ 900-1000 局独立评估精度）。
同一副牌 = 手动 setup 一次 → deepcopy 两份（含 rng 状态）→ 各自挂 strat → phaseLoop。

用法: python src/train/paired_eval.py --ckpt-a data_rl/sg2_v5/dqn_ep59000.pt \
      --ckpt-b data_rl/pass_low.pt --pairs 300 --tag "v5_vs_passlow"
输出: mean(diff) + 95%CI + 配对显著性（diff>0 且 CI 不含 0 → A 更优）
"""
import argparse
import copy
import math
import os
import random
import statistics
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_qnet(ckpt_path, vocab):
    from src.train.sg2_train import QNet
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(ckpt_path, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()
    return qnet


def play_landlord(game, strat, tok, vocab, buf, tau=0.1, landlord_mode='dqn'):
    """deepcopy 的初始局上跑 phaseLoop，返回 (zhu_win_flag, rounds)。
    关键：先 deepcopy 再派生 base_seed——只在副本上消费 rng，不动共享 game，
    否则 A 跑完 game 状态前进，B 拷贝到不同状态 → 配对失效。"""
    from src.train.sg2_train import DQNAgent, IdentityStrat, ReplayBuffer
    from engine.ai import RuleAI
    g = copy.deepcopy(game)                 # 同牌副本（先拷，避免消费共享 game 的 rng）
    base_seed = g.rng.random()              # 从副本派生（两副本 rng 相同 → base_seed 相同）
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    if landlord_mode == 'rules':
        g.strat = base          # B 侧 = 纯规则（地主/农民都规则 = 规则自对弈基线）
    else:
        agent = DQNAgent(strat.qnet, tok, vocab, buf, 'cpu', tau=tau)
        agent.opp = base
        g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False))
    except Exception as _e:
        return 0.0, 0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-a', required=True)
    ap.add_argument('--ckpt-b', required=True)
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--tau', type=float, default=0.0,
                    help='评估温度：0=argmax（确定性，A/A 应 100%）；>0=softmax 采样')
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--tag', default='ab')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import ReplayBuffer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    qnet_a = load_qnet(args.ckpt_a, vocab)
    buf_a = ReplayBuffer(8)
    if args.ckpt_b == 'rules':
        side_b_mode = 'rules'
        qnet_b = None
        buf_b = None
        from engine.ai import RuleAI
        class RulesCarrier:
            pass
        strat_b = RulesCarrier()
    else:
        side_b_mode = 'dqn'
        qnet_b = load_qnet(args.ckpt_b, vocab)
        buf_b = ReplayBuffer(8)
        class Carrier:
            def __init__(self, q):
                self.qnet = q
        strat_b = Carrier(qnet_b)

    # 挂 qnet 到 strat 占位（play_landlord 用 strat.qnet）
    class CarrierA:
        def __init__(self, q):
            self.qnet = q
    strat_a = CarrierA(qnet_a)

    diffs = []
    rounds_a, rounds_b = [], []
    # 赢/输局轮数拆分（对每边：该局 w==1 记入赢局桶，w==0 记入输局桶）
    win_r_a, loss_r_a = [], []
    win_r_b, loss_r_b = [], []
    # stall 统计（轮数上限兜底判罚，可能污染结论：地主血多判地主赢）
    stall_a_n = stall_a_win = stall_b_n = stall_b_win = 0
    n_err = 0
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        # 构造 + setup 一次
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception as e:
            n_err += 1
            continue
        w_a, ra, stall_a = play_landlord(g0, strat_a, tok, vocab, buf_a,
                                          tau=args.tau, landlord_mode='dqn')
        w_b, rb, stall_b = play_landlord(g0, strat_b, tok, vocab,
                                          buf_b if side_b_mode == 'dqn' else ReplayBuffer(8),
                                          tau=args.tau, landlord_mode=side_b_mode)
        diffs.append(w_b - w_a)
        rounds_a.append(ra)
        rounds_b.append(rb)
        (win_r_a if w_a >= 0.5 else loss_r_a).append(ra)
        (win_r_b if w_b >= 0.5 else loss_r_b).append(rb)
        if stall_a:
            stall_a_n += 1
            if w_a >= 0.5:
                stall_a_win += 1
        if stall_b:
            stall_b_n += 1
            if w_b >= 0.5:
                stall_b_win += 1
        if (pair + 1) % 100 == 0:
            print(f"  {pair+1} 对: mean(diff) {statistics.mean(diffs):+.3f} "
                  f"({sum(1 for d in diffs if d>0)} A优 / {sum(1 for d in diffs if d<0)} B优 / "
                  f"{sum(1 for d in diffs if d==0)} 平)", flush=True)

    n = len(diffs)
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ci_lo = md - 1.96 * se
    ci_hi = md + 1.96 * se
    # 配对显著性：t = md/se
    t = md / se if se > 0 else 0.0
    print(f"\n===== 配对评估 {args.tag}（{n} 对同牌双跑）=====")
    print(f"diff = w(B) - w(A): mean {md:+.4f}")
    print(f"  diff mean {md:+.3f} | 95%CI [{ci_lo:+.3f}, {ci_hi:+.3f}] | t={t:.2f}")
    # 单边检验：A 是否显著优于 B（diff = B - A < 0 表示 A 优）
    sig_a = ci_hi < 0   # diff 上界 < 0 → A 显著更优
    sig_b = ci_lo > 0   # diff 下界 > 0 → B 显著更优
    if sig_a:
        print("→ A 显著更优（CI 全负）")
    elif sig_b:
        print("→ B 显著更优（CI 全正）")
    else:
        print("→ 差异不显著（CI 含 0），噪声带内")
    # 绝对胜率（值得注意：这些是"各自独立跑的胜率"，配对 diff 才是标尺）
    nA = len(rounds_a)
    nB = len(rounds_b)
    # w_a/w_b 在收集时已分桶（win_r_a = w_a==1 的局）
    wa_abs = 100 * len(win_r_a) / max(1, nA)
    wb_abs = 100 * len(win_r_b) / max(1, nB)
    print(f"绝对胜率: w(A) {wa_abs:.1f}% (n={nA}) | w(B) {wb_abs:.1f}% (n={nB})")
    print(f"赢局均轮: A {statistics.mean(win_r_a) if win_r_a else 0:.1f} (n={len(win_r_a)}) "
          f"| B {statistics.mean(win_r_b) if win_r_b else 0:.1f} (n={len(win_r_b)})")
    print(f"输局均轮: A {statistics.mean(loss_r_a) if loss_r_a else 0:.1f} (n={len(loss_r_a)}) "
          f"| B {statistics.mean(loss_r_b) if loss_r_b else 0:.1f} (n={len(loss_r_b)})")
    print(f"总均轮 A {statistics.mean(rounds_a):.1f} | B {statistics.mean(rounds_b):.1f} | err {n_err}")
    print(f"stall 兜底局: A {stall_a_n}/{max(1,nA)} = {100*stall_a_n/max(1,nA):.0f}% "
          f"(其中地主赢 {stall_a_win}) | "
          f"B {stall_b_n}/{max(1,nB)} = {100*stall_b_n/max(1,nB):.0f}% "
          f"(其中地主赢 {stall_b_win})")


if __name__ == '__main__':
    main()