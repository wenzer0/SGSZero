# -*- coding: utf-8 -*-
"""M2 锚有效性检验 A/B（零训练，最高信息量，2026-11-08 用户第二步）。

怀疑：v6/gen 锚是「只训过地主视角的 QNet 去指挥农民」→ 农民可能残废 →
分锚表「v6/gen 涨、rule 横盘」不是策略变强而是锚自己在瓦解。

A = v6_net 当农民（AnchorStrat kind='v6'，农民视角 qnet 出牌）vs 规则地主
B = 规则 AI 当农民 vs 同一批规则地主
同牌（seed0 固定）300+300 对，只比「农民侧胜率」（fan 赢率）。

判读：
  A 的农民胜率显著低于 B → 坐实「锚是残废对手」
  A ≈ B                → v6 当农民不弱，锚有效（反面证据，用户认错）

用法: python src/train/diag_anchor_validity.py --pairs 300
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def play_farmer_strategy(g0, qnet, tok, vocab, dev, kind):
    """deepcopy g0，地主=规则，农民=v6/gen 锚或规则。返回 fan 赢标志。"""
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.m2_min import AnchorStrat
    g = copy.deepcopy(g0)
    bs = g.rng.random()
    base = RuleAI(rng=random.Random(int(bs * 10**9)))
    ag = AnchorStrat(qnet, tok, vocab, kind, dev)
    ag.opp = base
    class Strat:
        def __init__(s, op2):
            s.op2 = op2
        def __getattr__(s, name):
            return getattr(s.op2, name)
        def use_phase_action(s, game, p):
            if p.identity != 'zhu':       # 农民走锚
                return ag.use_phase_action(game, p)
            return s.op2.use_phase_action(game, p)
    g.strat = Strat(base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        return 1 if g.winner == 'fan' else 0
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own)
    qnet.eval()

    # 同牌池（seed0 固定，300 对一致）
    games = []
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        games.append(g0)

    def run(kind):
        ws = [play_farmer_strategy(g, qnet if kind != 'rule' else None,
                                   tok, vocab, dev, kind) for g in games]
        n = len(ws)
        m = 100.0 * sum(ws) / max(1, n)
        se = 100.0 * math.sqrt(m * (100 - m) / max(1, n)) / 100.0 * 2 if n > 1 else 0
        half = 1.96 * math.sqrt((m / 100.0) * (1 - m / 100.0) / max(1, n)) * 100
        return m, half, n

    print(f"===== 锚有效性检验（{args.pairs} 对，同牌 seed0={args.seed0}，农民胜率=fan 赢）=====")
    mA, hA, nA = run('v6')
    print(f"A: v6 锚当农民 vs 规则地主 → 农民胜率 {mA:.1f}% ± {hA:.1f} (N={nA})")
    mB, hB, nB = run('rule')
    print(f"B: 规则 AI 当农民 vs 规则地主 → 农民胜率 {mB:.1f}% ± {hB:.1f} (N={nB})")
    d = mA - mB
    sd = math.sqrt((hA / 1.96) ** 2 + (hB / 1.96) ** 2)
    print(f"A−B 农民胜率差: {d:+.1f}pt ± {1.96*sd:.1f} (CI [{d-1.96*sd:+.1f}, {d+1.96*sd:+.1f}])")
    if mA < mB and (mB - mA) > 1.96 * sd:
        print("→ v6 锚当农民显著弱于规则 AI → 『锚是残废对手』坐实，分锚表整组作废")
    else:
        print("→ v6 锚当农民不弱于规则 AI → 锚有效（反面对照成立，分锚表可作判读）")


if __name__ == '__main__':
    main()