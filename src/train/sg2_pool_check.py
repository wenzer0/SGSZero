# -*- coding: utf-8 -*-
"""池配置验证（阶段2 跑前）：DQN 对 ①规则AI 与 ②规则AI+ε0.2 各打 100 局。

目的（用户第五步）：确认池配置生效：
  - 对①胜率应接近 50-60%
  - 对②胜率应略高（ε0.2 会犯错）
若对②反而低于① → ε 扰动方向错（扰动到更优而非随机），先修再跑 8h。

用法: python src/train/sg2_pool_check.py --games 100
"""
import argparse
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class RuleAIEps:
    """规则 AI + ε 随机：ε 概率下随机选一个合法动作（非"更优"）。"""
    def __init__(self, base, rng, eps=0.2):
        self.base = base
        self.rng = rng
        self.eps = eps

    def __getattr__(self, name):
        return getattr(self.base, name)

    def use_phase_action(self, game, p):
        if self.rng.random() < self.eps:
            # 随机出任意手牌（合法目标取第一个）
            from engine.cards import Card
            legal = [c for c in p.hand]
            if not legal:
                return self.base.use_phase_action(game, p)
            c = self.rng.choice(legal)
            card = Card(c.name, getattr(c, 'suit', 'spade'), getattr(c, 'number', 1))
            tgts = []
            for q in game.alive_players():
                if q is p:
                    continue
                try:
                    ok, _ = game.can_use(p, card, [q], as_card=card)
                except Exception:
                    ok = False
                if ok:
                    tgts.append(q)
                    break
            if card.cardtype == 'equip':
                if c in p.hand:
                    p.hand.remove(c)
                    game.discard.append(c)
                    game.lost_hand_card(p)
                return True
            if tgts:
                try:
                    game.use_card(p, c, [tgts[0]])
                    return True
                except Exception:
                    pass
            return self.base.use_phase_action(game, p)
        return self.base.use_phase_action(game, p)


def run_vs(games, make_opponent, qnet, tok, vocab, tau=1.0):
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_dqn_smoke import DQNPlayer
    import torch
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    for i in range(games):
        rng = random.Random(i)
        # 地主 = DQN，农民 = opponent（DQN 训练方视角=地主）
        base = RuleAI(rng=rng)
        opp = make_opponent(base, rng)
        g = DoudizhuGame(rng=rng, strat=opp, mode='normal')
        dp = DQNPlayer(qnet, tok, vocab, base, rng, tau=tau)
        # 注意：engine strat 全局只有一个 → DQN 需要按身份接入
        # 简单做法：strat=opp，但地主玩家用 DQN 决策（DP 包一层按身份分流）
        g.strat = _IdentityStrat(dp, opp)
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        wins[res['winner']] += 1
        rounds.append(res.get('rounds'))
    n = max(1, games)
    return 100 * wins['zhu'] / n, sum(rounds) / max(1, len(rounds))


class _IdentityStrat:
    """按身份分流：地主=DQN，农民=opp（池验证用）。"""
    def __init__(self, dqn, opp):
        self.dqn = dqn
        self.opp = opp

    def __getattr__(self, name):
        return getattr(self.opp, name)

    def use_phase_action(self, game, p):
        if p.identity == 'zhu':
            return self.dqn.use_phase_action(game, p)
        return self.opp.use_phase_action(game, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    args = ap.parse_args()

    import torch
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_dqn_smoke import QNet

    qnet = QNet(len(vocab))
    sd = torch.load(os.path.join(ROOT, 'data_v10', 'taskA_model.pt'), map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    own = qnet.state_dict()
    for k in ('emb.weight', 'norm.weight', 'norm.bias'):
        if k in sd:
            own[k] = sd[k]
    for k in sd:
        if k.startswith('encoder.') and k in own:
            own[k] = sd[k]
    qnet.load_state_dict(own)
    if torch.cuda.is_available():
        qnet = qnet.cuda()
    qnet.eval()
    tok = Tokenizer(vocab)

    w1, r1 = run_vs(args.games, lambda b, r: b, qnet, tok, vocab)
    w2, r2 = run_vs(args.games, lambda b, r: RuleAIEps(b, r, 0.2), qnet, tok, vocab)
    print(f"===== 池配置验证（{args.games}局，DQN 初始态）=====")
    print(f"对①规则AI原版: 地主 {w1:.0f}% 均轮 {r1:.1f}")
    print(f"对②规则AI+ε0.2: 地主 {w2:.0f}% 均轮 {r2:.1f}")
    print(f"→ {'✅ 对②略高/相当（池配置正常）' if w2 >= w1 - 5 else '❌ 对②反而低→ε扰动方向错，先修'} ")


if __name__ == '__main__':
    main()