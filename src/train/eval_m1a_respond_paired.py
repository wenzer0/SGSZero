# -*- coding: utf-8 -*-
"""M1a 整局配对非劣检验（单变量只开 respond）。

A 臂：respond 走规则 AI（m1a_respond_on=False）
B 臂：respond 走 M1a 新头（dt_emb+m1a_head 已 warm start），其余接口全规则
同牌双跑（deepcopy-first），300 对。
判据（用户）：CI 下界 ≥ -2pt（允许轻微下降；M1a 非变强，变强是 M1b）

用法: python src/train/eval_m1a_respond_paired.py --pairs 300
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


def load_qnet(ckpt_path, vocab, m1a_extra=None):
    from src.train.sg2_train import QNet
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(ckpt_path, map_location='cpu')
    # 载 v6 权重（缺 dt_emb/m1a_head → strict=False）；再载 M1a 增量
    qnet.load_state_dict(ck, strict=False)
    if m1a_extra:
        ex = torch.load(m1a_extra, map_location='cpu')
        qnet.dt_emb.weight.data = ex['dt_emb.weight']
        qnet.m1a_head[0].weight.data = ex['m1a_head.0.weight']
        qnet.m1a_head[0].bias.data = ex['m1a_head.0.bias']
        qnet.m1a_head[2].weight.data = ex['m1a_head.2.weight']
        qnet.m1a_head[2].bias.data = ex['m1a_head.2.bias']
    qnet.eval()
    return qnet


def play_landlord(game, tok, vocab, buf, qnet, tau=0.0, respond_head=False,
                 count_triggers=False):
    """deepcopy 初始局跑 phaseLoop；地主=DQN（respond 可选走新头），农民规则。"""
    from src.train.sg2_train import DQNAgent, IdentityStrat
    from engine.ai import RuleAI
    g = copy.deepcopy(game)                 # 先拷，避免消费共享 game 的 rng
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    agent = DQNAgent(qnet, tok, vocab, buf, 'cpu', tau=tau)
    agent.opp = base
    agent.m1a_respond_on = respond_head      # 只开 respond（单变量）
    agent.m1a_on = False                     # discard 等其余走规则
    counter = {'n': 0}
    if count_triggers:
        orig_r = agent.respond
        def counting_respond(game, p, card_spec, prompt='', evt='respond'):
            counter['n'] += 1
            return orig_r(game, p, card_spec, prompt, evt)
        agent.respond = counting_respond
    g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False)), counter['n']
    except Exception as _e:
        return 0.0, 0, False, counter['n']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--tau', type=float, default=0.0)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--m1a-extra', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head.pt'))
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
    qnet = load_qnet(args.ckpt, vocab, args.m1a_extra)   # 双臂共用同一 qnet 权重/头
    buf_a, buf_b = ReplayBuffer(8), ReplayBuffer(8)

    diffs = []
    win_r_a, loss_r_a = [], []
    win_r_b, loss_r_b = [], []
    stall_a = stall_b = 0
    trigger_a = trigger_b = 0
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        w_a, ra, sa, tga = play_landlord(g0, tok, vocab, buf_a, qnet, tau=args.tau,
                                         respond_head=False, count_triggers=True)
        w_b, rb, sb, tgb = play_landlord(g0, tok, vocab, buf_b, qnet, tau=args.tau,
                                         respond_head=True, count_triggers=True)
        diffs.append(w_b - w_a)
        (win_r_a if w_a >= 0.5 else loss_r_a).append(ra)
        (win_r_b if w_b >= 0.5 else loss_r_b).append(rb)
        stall_a += int(sa); stall_b += int(sb)
        trigger_a += tga; trigger_b += tgb

    n = len(diffs)
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ci_lo, ci_hi = md - 1.96 * se, md + 1.96 * se
    wa = 100 * len(win_r_a) / max(1, n)
    wb = 100 * len(win_r_b) / max(1, n)
    print(f"===== M1a respond 整局配对非劣检验（{n} 对）=====")
    print(f"diff = w(M1a respond) - w(规则 respond) = {md:+.3f} "
          f"| 95%CI [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"绝对胜率: A(规则) {wa:.1f}% | B(M1a) {wb:.1f}%")
    print(f"赢局均轮 A {statistics.mean(win_r_a) if win_r_a else 0:.1f} "
          f"| B {statistics.mean(win_r_b) if win_r_b else 0:.1f}")
    print(f"stall: A {stall_a} ({100*stall_a/max(1,n):.0f}%) | "
          f"B {stall_b} ({100*stall_b/max(1,n):.0f}%)")
    print(f"respond 触发（地主被要求响应次数）: A {trigger_a} ({trigger_a/max(1,n):.1f}/局) | "
          f"B {trigger_b} ({trigger_b/max(1,n):.1f}/局)")
    if ci_lo >= -0.02:
        print("→ ✅ CI 下界 ≥ -2pt：非劣检验通过（未把系统弄坏）")
    else:
        print("→ ❌ CI 下界 < -2pt：respond 新头显著拖累，回查 warm start")


if __name__ == '__main__':
    main()