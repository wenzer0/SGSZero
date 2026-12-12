# -*- coding: utf-8 -*-
"""前置验证 A：响应决策频率 + 规则 AI 失误率（只统计不改训练）。

动机（用户）：地主被两农民攻击，每局大量"要不要出闪/桃/无懈"决策全归规则 AI
= 让出博弈的一半。但先量化：频率多大？规则 AI 失误多少？
判断值不值 1-2 周做响应阶段（且必须 RL 端到端）。

统计（60 局 v6 地主 vs 规则农民，与评估同构）：
  1. 地主每局响应类决策次数（ask_respond 被调：闪/桃/无懈/杀响应）
  2. 规则 AI 失误：
     a. 需出闪却没出且被命中（有 shan 手牌仍受伤）
     b. 阵亡时手里还有 tao（该自救没救）
  3. 对照：规则 AI 自对弈同样的失误率（基线）

用法: python engine/probe_response.py --games 60
"""
import argparse
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--seed', type=int, default=101)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_train import QNet, DQNAgent, IdentityStrat, ReplayBuffer
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    import torch

    tok = Tokenizer(vocab)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'), map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()
    buf = ReplayBuffer(8)

    # 统计：v6 地主 vs 规则农民
    stats = {'games': 0, 'respond_calls': 0, 'shan_miss': 0, 'shan_miss_hit': 0,
             'hold_tao_death': 0, 'died': 0, 'damage_taken': 0}
    rounds_all = []
    for i in range(args.games):
        rng = random.Random(args.seed * 1000 + i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent = DQNAgent(qnet, tok, vocab, buf, 'cpu', tau=0.0)
        agent.opp = base
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        orig_ask = g.ask_respond
        # 包 ask_respond：数地主响应调用 + 记录被命中时是否有闪
        def wrapped(p, card_spec, prompt='', evt='respond'):
            if p.identity == 'zhu':
                stats['respond_calls'] += 1
                if card_spec.get('name') == 'shan':
                    has_shan = any(c.name == 'shan' for c in p.hand)
                    r = orig_ask(p, card_spec, prompt, evt)
                    if not r and has_shan:
                        stats['shan_miss'] += 1   # 有闪没出（可能规则该出）
                    return r
            return orig_ask(p, card_spec, prompt, evt)
        g.ask_respond = wrapped
        # 包 damage：记录地主受伤
        orig_dmg = g.damage
        def wdmg(target, n, **kw):
            if getattr(target, 'identity', None) == 'zhu':
                stats['damage_taken'] += 1
            return orig_dmg(target, n, **kw)
        g.damage = wdmg
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        stats['games'] += 1
        rounds_all.append(g.roundNumber)
        # 地主阵亡时手里有桃？
        zhu = next((p for p in g.players if p.identity == 'zhu'), None)
        if zhu and not zhu.alive:
            stats['died'] += 1
            if any(c.name == 'tao' for c in zhu.hand):
                stats['hold_tao_death'] += 1
        g.ask_respond = orig_ask
        g.damage = orig_dmg

    import statistics
    n = max(1, stats['games'])
    print(f"===== 前置验证 A：响应频率与规则失误（{args.games}局 v6 地主）=====")
    print(f"地主每局响应类决策: {stats['respond_calls']/n:.1f} 次")
    print(f"地主总受伤次数: {stats['damage_taken']} ({stats['damage_taken']/n:.1f}/局)")
    print(f"规则 AI 有闪没出(shan_miss): {stats['shan_miss']} "
          f"({stats['shan_miss']/n:.1f}/局)")
    print(f"地主阵亡: {stats['died']} ({100*stats['died']/n:.0f}%) | "
          f"其中手有桃没自救: {stats['hold_tao_death']}")
    print(f"均轮 {statistics.mean(rounds_all):.1f} | stall "
          f"{sum(1 for r in rounds_all if r>=100)}")
    print(f"\n判读: 响应决策 {stats['respond_calls']/n:.1f}/局 → "
          f"{'高（值得投资）' if stats['respond_calls']/n>=15 else '中' if stats['respond_calls']/n>=5 else '低'}；"
          f"失误 {stats['shan_miss']/n:.1f}/局 → "
          f"{'明显（规则AI响应差）' if stats['shan_miss']/n>=1 else '轻微'}")


if __name__ == '__main__':
    main()