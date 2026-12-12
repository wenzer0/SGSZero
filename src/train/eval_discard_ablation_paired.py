# -*- coding: utf-8 -*-
"""discard 边际贡献消融（2026-11-07，决定 M1b 投不投）。

A 臂 = 规则弃牌（v6 完整 DQN，respond 走规则）
B 臂 = 随机弃牌（随手牌随机取 num 张，其余与 A 相同）

判读（用户拍板）：
  掉分 > 3pt   → 值钱，M1b 值得投
  掉分 1-3pt   → 边际薄，先加稠密 reward 再投
  掉分 < 1pt   → 与 respond 同类，别投 RL

用法: python src/train/eval_discard_ablation_paired.py --pairs 600 --tau 0
"""
import argparse, copy, math, os, random, statistics, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class AblationStrat:
    """地主 use_phase 走 DQN；respond 两臂都走规则；choose_discard 按臂注入。"""
    def __init__(self, agent, opp, discard_fn=None):
        self.agent = agent
        self.opp = opp
        self.discard_fn = discard_fn
        self.triggers = {'discard': 0}

    def __getattr__(self, name):
        return getattr(self.opp, name)

    def use_phase_action(self, game, p):
        if p.identity == 'zhu':
            return self.agent.use_phase_action(game, p)
        return self.opp.use_phase_action(game, p)

    def respond(self, game, p, card_spec, prompt='', evt='respond'):
        return self.opp.respond(game, p, card_spec, prompt, evt)

    def choose_discard(self, game, p, num, area='h', prompt=''):
        if p.identity == 'zhu':
            self.triggers['discard'] += 1
            if self.discard_fn is not None:
                return self.discard_fn(game, p, num, area, prompt)
        return self.opp.choose_discard(game, p, num, area, prompt)


def random_discard(game, p, num, area='h', prompt=''):
    """随机弃 num 张（以随机性摧毁启发，测该决策点边际贡献）。"""
    cards = p.getPosCards(area)
    k = min(num, len(cards)) if cards else 0
    pick = random.sample(cards, k) if k > 0 else []
    if game.recorder is not None:
        game.record('chooseToDiscard', p, 'phaseDiscard',
                    {'cards': [c.name + str(getattr(c, 'number', '')) for c in pick],
                     'targets': [], 'bool': True})
    return pick


def play_landlord(game, tok, vocab, buf, qnet, tau=0.0, random_disc=False):
    """deepcopy 初始局跑 phaseLoop；地主=DQN，农民规则。"""
    from src.train.sg2_train import DQNAgent
    from engine.ai import RuleAI
    g = copy.deepcopy(game)                 # 先拷，避免消费共享 game 的 rng
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    agent = DQNAgent(qnet, tok, vocab, buf, 'cpu', tau=tau)
    agent.opp = base
    strat = AblationStrat(agent, base,
                          discard_fn=random_discard if random_disc else None)
    g.strat = strat
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False)), strat.triggers['discard']
    except Exception as _e:
        return 0.0, 0, False, strat.triggers['discard']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=600)
    ap.add_argument('--tau', type=float, default=0.0)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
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
    ck = torch_load = __import__('torch').load(args.ckpt, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()
    buf_a, buf_b = ReplayBuffer(8), ReplayBuffer(8)

    diffs, wa_list, wb_list = [], [], []
    stall_a = stall_b = 0
    trig_a = trig_b = 0
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        w_a, ra, sa, ta = play_landlord(g0, tok, vocab, buf_a, qnet, tau=args.tau,
                                        random_disc=False)
        w_b, rb, sb, tb = play_landlord(g0, tok, vocab, buf_b, qnet, tau=args.tau,
                                        random_disc=True)
        diffs.append(w_a - w_b)
        wa_list.append(w_a); wb_list.append(w_b)
        stall_a += int(sa); stall_b += int(sb)
        trig_a += ta; trig_b += tb

    n = len(diffs)
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ci_lo, ci_hi = md - 1.96 * se, md + 1.96 * se
    wa = 100 * sum(wa_list) / max(1, n)
    wb = 100 * sum(wb_list) / max(1, n)
    drop = 100 * md   # 掉分 = 规则 - 随机（配对）
    print(f"===== discard 边际贡献消融（{n} 对）=====")
    print(f"掉分(规则-随机) = {drop:+.1f}pt | 95%CI [{100*ci_lo:+.1f}, {100*ci_hi:+.1f}]")
    print(f"绝对胜率: A(规则弃牌) {wa:.1f}% | B(随机弃牌) {wb:.1f}%")
    print(f"stall: A {stall_a} ({100*stall_a/max(1,n):.0f}%) | B {stall_b} ({100*stall_b/max(1,n):.0f}%)")
    print(f"discard 触发（地主被要求弃牌）: A {trig_a} ({trig_a/max(1,n):.1f}/局) | B {trig_b} ({trig_b/max(1,n):.1f}/局)")
    if drop > 3:
        verdict = "✅ >3pt：discard 决策点值钱，M1b 值得投"
    elif drop >= 1:
        verdict = "⚠️ 1-3pt：边际薄，先加稠密 reward（弃牌质量/手牌价值差分）再投"
    else:
        verdict = "❌ <1pt：与 respond 同类，别投 RL，算力换给有贡献的决策点"
    print("→ " + verdict)


if __name__ == '__main__':
    main()
