# -*- coding: utf-8 -*-
"""诊断：B 臂 rollout 内的弃牌 Jaccard（含「规则同点」对照）。

在整局 rollout 中，每当地主弃牌（m1a_on 头决策），同时用规则 AI 在同一状态
算一遍「如果是规则会弃哪些」→ 记 模型集合 vs 规则集合 的 Jaccard。
回答：-3.8pt 是「分布漂移让头失效」（rollout Jaccard 远低于离线 68%）
      还是「离线 68% 本身就在整局付出系统代价」（rollout Jaccard≈68%）。
用法: python src/train/diag_rollout_discard_jaccard.py --games 200
"""
import argparse, copy, os, random, sys, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--m1a-extra', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc, DECISION)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = 'cpu'
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    ex = torch.load(args.m1a_extra, map_location='cpu')
    sd = qnet.state_dict()
    for k, v in ex.items():
        if k in sd and v.shape == sd[k].shape:
            sd[k].copy_(v)
    qnet.eval()

    stats = {'n': 0, 'jac_sum': 0.0, 'full': 0}
    rule_ref = RuleAI(rng=random.Random(0))

    def triples(cards):
        return {(c.name, getattr(c, 'number', None), c.suit) for c in cards}

    for gi in range(args.games):
        rng = random.Random(1000 + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(qnet, tok, vocab, ReplayBuffer(8), dev, tau=0.0, n_step=3)
        agent.opp = base
        agent.m1a_on = True
        agent.m1a_respond_on = False
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        # 包一层：决策前用规则同点算一次对照集合
        orig_cd = agent.choose_discard
        def cd(game, p, num, area='h', prompt=''):
            # 规则同点：clone 状态不可行（实体共享），改为在决策前采样手牌三元组
            # —— rollouts 中 p.hand 即当前真实手牌，规则会选「价值最低的 num 张」
            cards = p.getPosCards(area)
            cards_s = sorted(cards, key=base._card_value)
            rule_pick = triples(cards_s[:num])
            # 模型决策的实体现已移除 → 记录模型选的是哪张（从返回值推断）
            res = orig_cd(game, p, num, area, prompt)
            model_pick = triples(res)
            if rule_pick and (model_pick | rule_pick):
                inter = len(model_pick & rule_pick)
                union = len(model_pick | rule_pick)
                stats['jac_sum'] += inter / union
                if model_pick == rule_pick:
                    stats['full'] += 1
                stats['n'] += 1
            return res
        agent.choose_discard = cd
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
    n = max(1, stats['n'])
    print(f"===== rollout 内弃牌 Jaccard 诊断（{args.games} 局, {n} 个弃牌决策点）=====")
    print(f"rollout Jaccard = {100*stats['jac_sum']/n:.1f}% | 完全命中 = {100*stats['full']/n:.1f}%")
    print(f"对照：离线评估 Jaccard = 68.4%（m1a_ws_v2 采样分布）")
    interp = ("→ 分布漂移型：rollout 中头在未见分布上失效（Jaccard 显著低于 68%）"
              if 100*stats['jac_sum']/n < 55 else
              "→ 系统代价型：离线 68% 在整局中兑现，代价来自 32% 弃错组合（非漂移）")
    print(interp)


if __name__ == '__main__':
    main()
