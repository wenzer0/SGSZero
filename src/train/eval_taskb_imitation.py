# -*- coding: utf-8 -*-
"""对照：task B 纯模仿策略（model_taskb argmax 选牌）——与 v5 完全相同的身体。

目的（用户）：RL 是否净负收益的判定。
  task B 胜率 > 29%  → RL 负收益，DQN 方向重新评估
  task B ≈ 29%       → 模仿与 RL 都没到 48%，瓶颈在别处
  task B < 29%       → RL 有正贡献，只是幅度小
同 v5 身体：选牌=taskb（argmax），目标=座位序第一个，响应/弃牌/特殊牌=规则 AI，
只有地主使用阶段被接管（农民=规则 AI）。

用法: python src/train/eval_taskb_imitation.py --games 300 --seed 101
"""
import argparse
import json
import os
import random
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class TaskBImitationStrat:
    """地主=taskb选牌 + 规则AI身体；农民=规则AI。"""

    def __init__(self, model_b, tok_b, vocab_b, base, dev, rng):
        self.mb = model_b
        self.tb = tok_b
        self.vb = vocab_b
        self.base = base
        self.dev = dev
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.base, name)

    def use_phase_action(self, game, p):
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        from src.train.sg2_train import _snapshot, _enc
        if p.identity != 'zhu':
            return self.base.use_phase_action(game, p)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        # taskb 编码（与训练一致：tokenizer_v13 + taskb vocab）
        ids, hand_pos, _ = self.tb.encode_state_detailed(rec)
        if self.vb['[SELF]'] not in ids or not hand_sorted:
            return self.base.use_phase_action(game, p)
        e = _enc(rec, self.tb, self.vb, self.dev)   # t,m,hp（用 taskb 的 tok/vocab）
        if e is None:
            return self.base.use_phase_action(game, p)
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 24), dtype=torch.long).to(self.dev)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        n = len(ids)
        with torch.no_grad():
            logits = self.mb(t, m, hp, lm)[0]
        chosen_idx = logits.argmax(-1).item()
        if chosen_idx >= len(hand_sorted):
            return self.base.use_phase_action(game, p)
        chosen = hand_sorted[chosen_idx]
        card = Card(chosen.get('name'), chosen.get('suit') or 'spade',
                    chosen.get('number') or 1)
        # 特殊牌 → 规则 AI（与 v5 同）
        if card.cardtype == 'equip':
            return self.base._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return self.base._use_phased(game, p, card, [p])
        # 目标：座位序第一个合法（与 v5 同）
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
        if not tgts:
            return self.base.use_phase_action(game, p)
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return self.base.use_phase_action(game, p)
        try:
            game.use_card(p, phys, [tgts[0]])
            return True
        except Exception:
            return self.base.use_phase_action(game, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=300)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    # taskb 模型（与训练一致）
    vb = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.model_taskb import TaskBModel
    mb = TaskBModel(len(vb))
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location=args.device))
    mb.to(args.device)
    mb.eval()
    tb = Tokenizer(vb)

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_train import IdentityStrat

    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    t0 = time.time()
    n_err = 0
    for i in range(args.games):
        rng = random.Random(args.seed * 1000 + i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        player = TaskBImitationStrat(mb, tb, vb, base, args.device, rng)
        g.strat = IdentityStrat(player, base)
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            n_err += 1
            if n_err <= 3:
                print(f"[err i={i}] {type(e).__name__}: {str(e)[:70]}")
            continue
        wins[res['winner']] += 1
        rounds.append(res.get('rounds', 0))
    n = max(1, args.games)
    import math
    wr = 100 * wins['zhu'] / n
    se = 1.96 * math.sqrt(wr / 100 * (1 - wr / 100) / n) * 100
    print(f"===== task B 纯模仿（{args.games}局 seed={args.seed}）=====")
    print(f"对①(规则): 地主 {wr:.1f}% (95%CI {max(0,wr-se):.1f}-{min(100,wr+se):.1f}) "
          f"均轮 {sum(rounds)/max(1,len(rounds)):.1f}  err={n_err}  {time.time()-t0:.0f}s")
    print(f"对比: v5 DQN = 29% | 规则AI = 48%")


if __name__ == '__main__':
    main()