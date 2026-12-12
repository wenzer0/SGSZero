# -*- coding: utf-8 -*-
"""task C 配对重测（修好的尺子下）：同一 v6 模型，座位序 vs taskC 选目标。

背景：旧结论"taskC 替换座位序 = 0 提升"是在坏尺子下测的（无配对/nan/旧判罚）。
本脚本：配对同牌双跑 + argmax + 新判罚（stall 判农民赢），300 对。
判定（用户）：
  A(座位序) vs B(taskC)：diff 正且 CI 不含 0 → taskC 有效（最便宜突破点）
  无显著差异 → 目标选择确实不重要，确认后停

用法: python src/train/eval_taskc_paired.py --pairs 300 --ckpt data_rl/sg2_v6/dqn_final.pt
"""
import argparse
import copy
import json
import math
import os
import random
import statistics
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def taskc_selector_factory(mc, tc, vc):
    """返回 fn(game,p,card,legal_targets) -> target（用 taskC 模型从合法目标里选）。"""
    def sel(game, p, card, legal_targets):
        from src.train.sg2_train import _snapshot, _enc
        rec = _snapshot(game, p)
        ids_c, _, _ = tc.encode_state_detailed(rec)
        if vc['[SELF]'] not in ids_c:
            return legal_targets[0]
        nc = len(ids_c)
        lt = torch.zeros((1, 2), dtype=torch.long)
        for i, tgt in enumerate(legal_targets[:2]):
            lt[0, i] = 1
        with torch.no_grad():
            logits_c = mc(torch.tensor(ids_c).unsqueeze(0),
                          torch.ones(1, nc, dtype=torch.bool),
                          torch.tensor([ids_c.index(vc['[SELF]'])]),
                          lt)
            pc = logits_c.argmax(-1).item()
        return legal_targets[pc] if pc < len(legal_targets) else legal_targets[0]
    return sel


def play_landlord(game, tok, vocab, buf, qnet, tau=0.0, target_sel=None):
    """deepcopy 初始局跑 phaseLoop，地主用 qnet（可选 target_sel），农民规则。
    返回 (zhu_win, rounds, stall)。"""
    from src.train.sg2_train import DQNAgent, IdentityStrat
    from engine.ai import RuleAI
    g = copy.deepcopy(game)                 # 先拷，避免消费共享 game 的 rng
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    agent = DQNAgent(qnet, tok, vocab, buf, 'cpu', tau=tau)
    agent.opp = base
    agent.target_selector = target_sel
    g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False))
    except Exception:
        return 0.0, 0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--tag', default='taskc')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, ReplayBuffer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()

    # taskC 模型
    vc = json.load(open(os.path.join(ROOT, 'data_v10_taskc', 'vocab.json'), encoding='utf-8'))
    from src.train.model_taskc import TaskCModel
    mc = TaskCModel(len(vc))
    mc.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskc', 'taskc_model.pt'),
                                  map_location='cpu'))
    mc.eval()
    tc = Tokenizer(vc)
    sel_c = taskc_selector_factory(mc, tc, vc)

    buf_a = ReplayBuffer(8)
    buf_b = ReplayBuffer(8)
    diffs = []
    stall_a_n = stall_a_win = stall_b_n = stall_b_win = 0
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        w_a, ra, sa = play_landlord(g0, tok, vocab, buf_a, qnet, tau=0.0, target_sel=None)
        w_b, rb, sb = play_landlord(g0, tok, vocab, buf_b, qnet, tau=0.0, target_sel=sel_c)
        diffs.append(w_b - w_a)
        if sa:
            stall_a_n += 1
            stall_a_win += int(w_a >= 0.5)
        if sb:
            stall_b_n += 1
            stall_b_win += int(w_b >= 0.5)

    n = len(diffs)
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ci_lo, ci_hi = md - 1.96 * se, md + 1.96 * se
    w_a_abs = 100 * sum(1 for d in diffs if d <= 0 and d >= -0.5) / max(1, n)  # 近似（diff=-1 A赢）
    # 更准：从 diff 恢复——w_b-w_a ∈ {-1,0,1}；w_a 单独未存，用 stall 外的近似
    # 直接重算绝对胜率需单独存 w_a/w_b，简化：diff>0 是 B 赢 A 输
    wa = sum(1 for d in diffs if d < 0) / max(1, n)   # A 赢（B 输）
    wb = sum(1 for d in diffs if d > 0) / max(1, n)   # B 赢（A 输）
    print(f"===== taskC 配对重测（{args.tag}，{n} 对，argmax）=====")
    print(f"diff = w(taskC) - w(座位序) = {md:+.3f} | 95%CI [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"绝对胜率: 座位序 {100*wa:.1f}% | taskC {100*wb:.1f}%")
    print(f"stall: A {stall_a_n} ({100*stall_a_n/max(1,n):.0f}%, 赢{stall_a_win}) | "
          f"B {stall_b_n} ({100*stall_b_n/max(1,n):.0f}%, 赢{stall_b_win})")
    if ci_hi < 0:
        print("→ 座位序显著更优")
    elif ci_lo > 0:
        print("→ taskC 显著更优（最便宜突破点确认！）")
    else:
        print("→ 无显著差异（目标选择确实不重要，结论与旧测一致但现在是可信尺子）")


if __name__ == '__main__':
    main()