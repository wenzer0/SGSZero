# -*- coding: utf-8 -*-
"""阶段2 DQN 骨架（第一步：单对手冒烟，验证不崩）。

设计（用户拍板）：
  - DQN + softmax(q/tau) 采样（学分布，非 argmax）
  - Double DQN：online 选动作 / target 估值，target 每 1000 步硬更新
  - 共享 encoder（V13 预训练）+ 分层解冻（前 5k 局冻结 encoder，后解冻 lr=头/10）
  - reward = z*1.0 + 0.1*hp_diff_delta + 0.05*hand_diff_delta
  - 经验回放 50 万条；tau 1.0→0.5（后期，下限 0.3）

此骨架先做冒烟版：小 buffer(20k)、单对手(规则AI)、100 局验证不崩，
再决定是否进 24h 训练。

用法: python src/train/sg2_dqn_smoke.py --games 100 --episodes 20
"""
import argparse
import copy
import json
import os
import random
import sys
import collections

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ---------------- Q 网络（复用 TaskBModel 结构：hand_pos 位置打分 + masked） ----------------
class QNet(nn.Module):
    def __init__(self, vocab_size, d_model=512, layers=4, nhead=8, ff=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=ff, batch_first=True,
                                         norm_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.q_head = nn.Linear(d_model, 1)   # 对每个手牌位置打分 = Q(s, 该动作)

    def forward(self, tokens, mask, hand_pos, legal_mask=None):
        """返回 Q(s, a) per hand position (B, max_hand)。非法位置 -inf。"""
        x = self.emb(tokens)
        x = self.encoder(x, src_key_padding_mask=~mask)
        valid = hand_pos >= 0
        pos = hand_pos.clamp(min=0)
        idx = pos.unsqueeze(-1).expand(-1, -1, x.size(-1))
        hh = x.gather(1, idx)
        q = self.q_head(self.norm(hh)).squeeze(-1)
        q = q.masked_fill(~valid, -1e9)
        if legal_mask is not None:
            q = q.masked_fill(legal_mask == 0, -1e9)
        return q


# ---------------- 引擎接入：DQN 玩家 ----------------
class DQNPlayer:
    """DQN 决策玩家：出牌阶段用 Q 网络 softmax(q/tau) 采样选手牌位置。"""

    def __init__(self, qnet, tok, vocab, base, rng, tau=1.0):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.base = base
        self.rng = rng
        self.tau = tau
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _snapshot(self, game, p):
        from engine.selfplay import Recorder
        import tempfile
        rec = Recorder(0, open(os.path.join(tempfile.gettempdir(), '_dqn_tmp.jsonl'),
                               'w', encoding='utf-8'))
        snap = rec._player_state(game, p)
        snap['event'] = getattr(game, 'phase', 'phaseUse') or 'phaseUse'
        snap['phase'] = 1
        snap['deck'] = len(game.pile)
        snap['round'] = game.roundNumber + 1
        snap['others'] = []
        for q in sorted(game.alive_players(), key=lambda x: x.seat):
            if q is p:
                continue
            o_used = [getattr(c, 'name', c) for h in q.history
                      for c in h.get('useCard', []) + h.get('respond', [])][-12:]
            lu = getattr(game, 'last_use', None)
            o_last = {'c': lu['c'], 't': lu.get('t', [])} if lu and lu.get('p') is q else {}
            o_resp = [getattr(c, 'name', c) for h in q.history
                      for c in h.get('respond', [])][-12:]
            snap['others'].append({
                'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                'handCount': q.countCards('h'), 'identity': q.identity,
                'dead': not q.alive,
                'equips': [e.name for e in q.equips.values()],
                'judge': [j.name for j in q.judge_area],
                'turned': False, 'linked': False, 'marks': {},
                'used': o_used, 'lastUsed': o_last, 'resp': o_resp,
            })
        return {'state': snap, 'result': {}}

    def use_phase_action(self, game, p):
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        rec = self._snapshot(game, p)
        # 冒烟版：不区分 A 判出/不出（简化），直接 Q 网络选动作或过
        ids, hand_pos, _ = self.tok.encode_state_detailed(rec)
        if self.vocab['[SELF]'] not in ids:
            return self.base.use_phase_action(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        legal = compute_legal_mask(game, p, hand_sorted)
        if not any(legal) or not hand_sorted:
            return self.base.use_phase_action(game, p)
        n = len(ids)
        t = torch.tensor(ids).unsqueeze(0).to(self.dev)
        m = torch.ones(1, n, dtype=torch.bool).to(self.dev)
        hp = torch.full((1, 24), -1, dtype=torch.long).to(self.dev)
        k = min(len(hand_pos), 24)
        hp[0, :k] = torch.tensor(hand_pos[:k]).to(self.dev)
        lm = torch.zeros((1, 24), dtype=torch.long).to(self.dev)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        # softmax(q/tau) 采样（非法位置已被 -inf）
        probs = torch.softmax(q / self.tau, dim=-1)
        # probs 里 -inf 位置为 0；若稀疏则随机均匀顶替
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
        if card.cardtype == 'equip':
            return self.base._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return self.base._use_phased(game, p, card, [p])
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


def smoke_test(qnet, tok, vocab, games=100, tau=1.0):
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    for i in range(games):
        rng = random.Random(i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        dp = DQNPlayer(qnet, tok, vocab, base, rng, tau=tau)
        g.strat = dp
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            print(f"[崩 seed{i}] {type(e).__name__}: {str(e)[:80]}")
            continue
        wins[res['winner']] += 1
        rounds.append(res.get('rounds'))
    n = max(1, games)
    print(f"===== DQN 骨架冒烟（{games}局, 单对手规则AI）=====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | "
          f"地主胜率 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/max(1,len(rounds)):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer

    # Q net：V13 encoder 预训练初始化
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
    smoke_test(qnet, tok, vocab, args.games)


if __name__ == '__main__':
    main()