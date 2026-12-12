# -*- coding: utf-8 -*-
"""M1-1 ③ 逐接口关断消融（纯推理 300~600 对，2026-11-08 用户）。

B 臂分别只关 wuxie / save / card_from 回规则，其余保持新头。
定位 -3.3pt（三接口全开）是 wuxie 单点还是三接口叠加。
判据：
  三头状态无关常数 + 掉分主要来自 wuxie → 信号结构撑不起状态相关学习（同根）
  掉分主要不来自 wuxie → 回查 save/card_from 候选构造

用法: python src/train/diag_m1_ablate.py --pairs 300 --off wuxie
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def build_strat(agent, base, off_set):
    from src.train.sg2_train import IdentityStrat

    class AblateStrat(IdentityStrat):
        def use_phase_action(self, game, p):
            if p.identity == 'zhu':
                return self.agent.use_phase_action(game, p)
            return self.opp.use_phase_action(game, p)

        def save(self, game, savior, dying):
            if 'save' not in off_set and savior.identity == 'zhu':
                return self.agent.save(game, savior, dying)
            return self.opp.save(game, savior, dying)

        def wuxie(self, game, p, ev):
            if 'wuxie' not in off_set and p.identity == 'zhu':
                return self.agent.wuxie(game, p, ev)
            return self.opp.wuxie(game, p, ev)

        def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
            if 'card_from' not in off_set and picker.identity == 'zhu':
                return self.agent.choose_card_from(game, t, picker, area, prompt, force)
            return self.opp.choose_card_from(game, t, picker, area, prompt, force)

    return AblateStrat(agent, base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'm1_1', 'm1_final.pt'))
    ap.add_argument('--off', default='none',
                    help='关断一个接口回规则: none/wuxie/save/card_from')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet
    from src.train.m1_1_train import M1Agent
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
    m1s = torch.load(args.ckpt, map_location='cpu')
    for k, v in m1s.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own, strict=False)
    qnet.eval()

    off_set = set() if args.off == 'none' else {args.off}

    def run_pair(mode_all_rule=False):
        wins = []
        for pair in range(args.pairs):
            rng = random.Random(args.seed0 * 10000 + pair)
            base0 = RuleAI(rng=rng)
            g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
            try:
                g0.setup()
            except Exception:
                wins.append(0)
                continue
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            base = RuleAI(rng=random.Random(int(b2 * 10**9)))
            agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)
            agent.opp = base
            agent.game = g
            g.strat = build_strat(agent, base, off_set)
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception:
                wins.append(0)
        return wins

    wins_b = run_pair()
    # A 臂对照 = 三接口全关（off_all），同 build_strat 结构
    off_all = {'save', 'wuxie', 'card_from'}
    wins_a = []
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            wins_a.append(0)
            continue
        g = copy.deepcopy(g0)
        b2 = g.rng.random()
        base = RuleAI(rng=random.Random(int(b2 * 10**9)))
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)
        agent.opp = base
        agent.game = g
        g.strat = build_strat(agent, base, off_all)
        g.recorder = None
        try:
            g.phaseLoop(start=g.zhu, max_rounds=100)
            wins_a.append(1 if g.winner == 'zhu' else 0)
        except Exception:
            wins_a.append(0)

    n = len(wins_a)
    ds = [b - a for a, b in zip(wins_a, wins_b)]
    md = statistics.mean(ds)
    se = statistics.stdev(ds) / math.sqrt(n) if n > 1 else 0.0
    wa = 100 * sum(wins_a) / max(1, n)
    wb = 100 * sum(wins_b) / max(1, n)
    off_nm = '无(全开)' if args.off == 'none' else args.off
    print(f"关断 {off_nm}: 新头不开{off_nm} {wb:.1f}% vs 全规则 {wa:.1f}% "
          f"| diff {100*md:+.1f}pt CI [{100*(md-1.96*se):+.1f}, {100*(md+1.96*se):+.1f}] | N={n}")


if __name__ == '__main__':
    main()