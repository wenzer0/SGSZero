# -*- coding: utf-8 -*-
"""对照实验：任务 C 模型替换写死的座位序选目标（假设验证，非最终部署）。

背景（用户）：DQN 只学选牌，选目标是"座位序第一个合法目标"（写死）。
用已训好的 taskc 模型（end-to-end 66.5%）在推理时选目标，验证"选目标"维度值不值。

判据（用户）：
  31% → 38%+      假设成立，方案 A 值得投（3-5 天）
  31% → 33% 左右   部分成立，收益有限
  胜率没变         假设错了，截断不是瓶颈 → 查 Q 质量或上搜索

用法: python src/train/eval_taskc_control.py --ckpt data_rl/sg2_v5/dqn_ep59000.pt --games 300 --seed 111
"""
import argparse
import os
import random
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class DQNTaskCPlayer:
    """DQN 选牌 + taskc 选目标（替换座位序）。其余同 v5。"""

    def __init__(self, qnet, tok, vocab, taskc_model, taskc_tok, taskc_vocab, base, rng, tau=0.1, device='cpu'):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.mc = taskc_model
        self.tc = taskc_tok
        self.vc = taskc_vocab
        self.base = base
        self.rng = rng
        self.tau = tau
        self.dev = device

    def __getattr__(self, name):
        return getattr(self.base, name)

    def use_phase_action(self, game, p):
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        if p.identity != 'zhu':
            return self.base.use_phase_action(game, p)
        from src.train.sg2_train import _snapshot, _enc
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return self.base.use_phase_action(game, p)
        legal = compute_legal_mask(game, p, hand_sorted)
        if not any(legal):
            return self.base.use_phase_action(game, p)
        t, m, hp = e
        lm = torch.zeros((1, 24), dtype=torch.long).to(self.dev)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        qs = q - q.max().clamp(min=0)
        probs = torch.softmax(qs / self.tau, dim=-1)
        if probs.max().item() <= 0:
            legal_idx = [j for j in range(len(legal)) if legal[j]]
            chosen_idx = self.rng.choice(legal_idx) if legal_idx else 0
        else:
            chosen_idx = torch.multinomial(probs, 1).item()
        if chosen_idx >= len(hand_sorted):
            return self.base.use_phase_action(game, p)
        chosen = hand_sorted[chosen_idx]
        card = Card(chosen.get('name'), chosen.get('suit') or 'spade',
                    chosen.get('number') or 1)
        # 特殊牌：转规则 AI（与 v5 一致，这些不依赖选目标）
        if card.cardtype == 'equip':
            return self.base._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return self.base._use_phased(game, p, card, [p])
        # 合法目标（can_use 判定）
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
        if not tgts:
            return self.base.use_phase_action(game, p)
        # ---- 任务 C 选目标（替换座位序）----
        rec_c = _snapshot(game, p)
        ids_c, _, _ = self.tc.encode_state_detailed(rec_c)
        nc = len(ids_c)
        lt = torch.zeros((1, 2), dtype=torch.long).to(self.dev)
        for i, tgt in enumerate(tgts[:2]):
            lt[0, i] = 1
        with torch.no_grad():
            logits_c = self.mc(torch.tensor(ids_c).unsqueeze(0).to(self.dev),
                               torch.ones(1, nc, dtype=torch.bool).to(self.dev),
                               torch.tensor([ids_c.index(self.vc['[SELF]'])]).to(self.dev),
                               lt.to(self.dev))
            pc = logits_c.argmax(-1).item()
        tgt = tgts[pc] if pc < len(tgts) else tgts[0]
        # ---- 打出（与 v5 一致）----
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return self.base.use_phase_action(game, p)
        try:
            game.use_card(p, phys, [tgt])
            return True
        except Exception:
            return self.base.use_phase_action(game, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v5', 'dqn_ep59000.pt'))
    ap.add_argument('--games', type=int, default=300)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet

    # DQN（选牌）
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location=args.device)
    qnet.load_state_dict(ck, strict=False)
    qnet.to(args.device)
    qnet.eval()
    tok = Tokenizer(vocab)

    # 任务 C（选目标）——与任务C 训练一致（v13 tokenizer + taskc vocab）
    vc = json_load(os.path.join(ROOT, 'data_v10_taskc', 'vocab.json'))
    from src.train.model_taskc import TaskCModel
    mc = TaskCModel(len(vc))
    mc.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskc', 'taskc_model.pt'),
                                  map_location=args.device))
    mc.to(args.device)
    mc.eval()
    tc = Tokenizer(vc)

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    t0 = time.time()
    for i in range(args.games):
        rng = random.Random(args.seed * 1000 + i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        player = DQNTaskCPlayer(qnet, tok, vocab, mc, tc, vc, base, rng, args.tau, args.device)
        from src.train.sg2_train import IdentityStrat
        g.strat = IdentityStrat(player, base)
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        wins[res['winner']] += 1
        rounds.append(res.get('rounds'))
    n = max(1, args.games)
    dt = time.time() - t0
    wr = 100 * wins['zhu'] / n
    # 二项 95%CI
    import math
    se = 1.96 * math.sqrt(wr / 100 * (1 - wr / 100) / n) * 100
    print(f"===== DQN+TaskC 对照（{args.games}局 seed={args.seed}）=====")
    print(f"对①(规则): 地主 {wr:.1f}% (95%CI {max(0,wr-se):.1f}-{min(100,wr+se):.1f}) "
          f"均轮 {sum(rounds)/max(1,len(rounds)):.1f}  {dt:.0f}s")
    print(f"对比: v5 座位序 = 31.3% (seed0)/29.0%(111)/26.3%(222)，噪声带 ±2.5pt")


def json_load(path):
    import json
    with open(path, encoding='utf-8') as f:
        return json.load(f)


if __name__ == '__main__':
    main()