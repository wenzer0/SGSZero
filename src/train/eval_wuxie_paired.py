# -*- coding: utf-8 -*-
"""M1 筛选：wuxie 整局配对（同牌双跑，600 对）。

A  = 规则 wuxie
B1 = 有效点条件翻转（规则打→不打 / 规则不打→打）
B2 = 恒定不打（有效点也不打）
只改地主侧 wuxie（IdentityStrat.wuxie 分流），respond/discard/其余走规则。

硬验收：B1 翻转次数必须 >0（打印），A/A 100% 同牌双跑一致照旧。
六项必报：diff CI / 绝对胜率 / 赢局均轮 / stall 率 / 触发数 / N。

判据（整局胜率口径，先写死）：
  A-B 掉分 >5pt 且 CI 不含 0 → 该点值钱，按「地主侧有效点×掉分」排序
  掉分 2~5pt                  → 中间带，先报锦囊触发率与有效点分布
  掉分 <2pt 或 CI 跨 0        → 先查固定规则对手是否真在用锦囊，别直接判无价值
★ 掉分大 = 下行损失（搞砸代价大），不是上行空间。

用法: python src/train/eval_wuxie_paired.py --pairs 600
"""
import argparse, copy, math, os, random, statistics, sys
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


def play_landlord(game, tok, vocab, qnet, mode):
    """deepcopy 同牌副本，地主 DQN + wuxie 按 mode，农民规则。"""
    from src.train.sg2_train import DQNAgent, IdentityStrat, ReplayBuffer
    from engine.ai import RuleAI
    g = copy.deepcopy(game)
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    agent = DQNAgent(qnet, tok, vocab, ReplayBuffer(8), 'cpu', tau=0.0)
    agent.opp = base
    agent.wuxie_mode = mode          # None=A / 'flip'=B1 / 'never'=B2
    agent.wuxie_flag = 'flip'
    agent.wuxie_flips = [0]
    agent.m1a_on = False
    agent.m1a_respond_on = False
    g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False)), agent.wuxie_flips[0]
    except Exception:
        return 0.0, 0, False, agent.wuxie_flips[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=600)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--seed0', type=int, default=0)
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    qnet = load_qnet(args.ckpt, vocab)

    def run_pairs(mode_b, tag):
        diffs, wsa, wsb, sa, sb, tb = [], 0, 0, 0, 0, 0
        flips = 0
        for pair in range(args.pairs):
            rng = random.Random(args.seed0 * 10000 + pair)
            base0 = RuleAI(rng=rng)
            g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
            try:
                g0.setup()
            except Exception:
                continue
            wa, ra, sa_, ta = play_landlord(g0, tok, vocab, qnet, None)
            wb, rb, sb_, tb_ = play_landlord(g0, tok, vocab, qnet, mode_b)
            diffs.append(wb - wa)
            wsa += int(wa >= 0.5); wsb += int(wb >= 0.5)
            sa += int(sa_); sb += int(sb_)
            tb += tb_
            flips += tb_
        n = len(diffs)
        md = statistics.mean(diffs)
        sd = statistics.stdev(diffs) if n > 1 else 0.0
        se = sd / math.sqrt(n)
        return (n, md, md - 1.96 * se, md + 1.96 * se,
                100 * wsa / max(1, n), 100 * wsb / max(1, n),
                sa, sb, flips)

    print(f"===== wuxie 整局配对（{args.pairs} 对，A=规则）=====")
    for mode, tag in (('flip', 'B1 条件翻转'), ('never', 'B2 恒定不打')):
        n, md, lo, hi, wa, wb, sa, sb, flips = run_pairs(mode, tag)
        print(f"[A vs {tag}]")
        print(f"  diff = w(B) - w(A) = {md:+.3f} | 95%CI [{lo:+.3f}, {hi:+.3f}]")
        print(f"  绝对胜率: A(规则) {wa:.1f}% | B({tag}) {wb:.1f}%")
        print(f"  stall: A {sa} | B {sb} | B 有效点翻转 {flips} 次（{flips/max(1,n):.2f}/局）")
        drop = -100 * md
        if drop > 5 and not (lo < 0 < hi):
            print(f"  → 掉分 {drop:.1f}pt CI 不含 0 → 该点值钱（下行损失），按地主侧有效点×掉分排序")
        elif drop >= 2:
            print(f"  → 掉分 {drop:.1f}pt（2-5 中间带）→ 先报锦囊触发率与有效点分布")
        else:
            print(f"  → 掉分 {drop:.1f}pt 或 CI 跨 0 → 先查固定规则对手是否真在用锦囊，别判无价值")
    # A/A 自验（A 双跑一致性）
    dd = []
    for pair in range(min(50, args.pairs)):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        w1, _, _, _ = play_landlord(g0, tok, vocab, qnet, None)
        w2, _, _, _ = play_landlord(g0, tok, vocab, qnet, None)
        dd.append(w1 == w2)
    print(f"A/A 双跑一致: {100*sum(dd)/max(1,len(dd)):.0f}% ({sum(dd)}/{len(dd)})")


if __name__ == '__main__':
    main()