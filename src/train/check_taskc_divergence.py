# -*- coding: utf-8 -*-
"""分歧率检查：taskc 选的目标 vs 座位序第一个合法目标，在真实决策上对比。

目的（用户）：判定 taskc 对照是否有效。
  分歧 <10%   → 实验无效（多数情况只有一个合法目标，谁选都一样）→ 重做对照
  分歧 20-40% → 实验有效，"目标不重要"成立
  分歧 >40%   → 实验有效且结论强，方案 A 划掉
同时统计多目标比例（>1 个合法目标的决策占比），否则分歧率低无法归因。

用法: python src/train/check_taskc_divergence.py --games 60 --seed 111
"""
import argparse
import json
import os
import random
import sys
import collections

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def _enc(rec, tok_, vocab_, dev):
    from src.train.sg2_train import _enc as e
    return e(rec, tok_, vocab_, dev)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--seed', type=int, default=111)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v5', 'dqn_ep59000.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, _snapshot, IdentityStrat
    from engine.shared_legal import compute_legal_mask
    from engine.cards import Card

    qnet = QNet(len(vocab))
    ck = torch.load(args.ckpt, map_location='cpu')
    qnet.load_state_dict(ck)
    qnet.eval()
    tok = Tokenizer(vocab)

    vc = json.load(open(os.path.join(ROOT, 'data_v10_taskc', 'vocab.json'), encoding='utf-8'))
    from src.train.model_taskc import TaskCModel
    mc = TaskCModel(len(vc))
    mc.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskc', 'taskc_model.pt'),
                                  map_location='cpu'))
    mc.eval()
    tc = Tokenizer(vc)

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    # 统计
    stat = collections.Counter()
    examples = []

    for i in range(args.games):
        rng = random.Random(args.seed * 1000 + i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        # 直接包一层：地主决策时记录分歧
        class ProbePlayer:
            def __init__(self, inner, base_):
                self.inner = inner
                self.base = base_

            def __getattr__(self, name):
                return getattr(self.base, name)

            def use_phase_action(self, game, p):
                if p.identity != 'zhu':
                    return self.base.use_phase_action(game, p)
                rec = _snapshot(game, p)
                st = rec['state']
                hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                                str(c.get('suit') or ''),
                                                                str(c.get('name'))))
                e = _enc(rec, tok, vocab, 'cpu')
                if e is None or not hand_sorted:
                    return self.base.use_phase_action(game, p)
                legal = compute_legal_mask(game, p, hand_sorted)
                if not any(legal):
                    return self.base.use_phase_action(game, p)
                t, m, hp = e
                lm = torch.zeros((1, 24), dtype=torch.long)
                for j in range(min(len(legal), 24)):
                    lm[0, j] = legal[j]
                with torch.no_grad():
                    q = qnet(t, m, hp, lm)[0]
                qs = q - q.max().clamp(min=0)
                probs = torch.softmax(qs / 0.1, dim=-1)
                if probs.max().item() <= 0:
                    legal_idx = [j for j in range(len(legal)) if legal[j]]
                    chosen_idx = rng.choice(legal_idx) if legal_idx else 0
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
                if len(tgts) == 0:
                    return self.base.use_phase_action(game, p)
                # 分歧记录
                stat['multi_target'] += 1 if len(tgts) > 1 else 0
                stat['targeted_decisions'] += 1
                # 座位序 = tgts[0]
                seat = tgts[0].name
                # taskc 选目标
                rec_c = _snapshot(game, p)
                ids_c, _, _ = tc.encode_state_detailed(rec_c)
                nc = len(ids_c)
                lt = torch.zeros((1, 2), dtype=torch.long)
                for jj, tgt in enumerate(tgts[:2]):
                    lt[0, jj] = 1
                with torch.no_grad():
                    logits_c = mc(torch.tensor(ids_c).unsqueeze(0),
                                  torch.ones(1, nc, dtype=torch.bool),
                                  torch.tensor([ids_c.index(vc['[SELF]'])]),
                                  lt)
                    pc = logits_c.argmax(-1).item()
                c_target = tgts[pc].name if pc < len(tgts) else tgts[0].name
                if c_target != seat:
                    stat['divergent'] += 1
                    if len(examples) < 5:
                        examples.append((card.name, [x.name for x in tgts], seat, c_target))
                # 打出
                phys = next((c for c in p.hand if c.name == card.name), None)
                if phys is not None:
                    try:
                        game.use_card(p, phys, [tgts[0]])
                        return True
                    except Exception:
                        pass
                return self.base.use_phase_action(game, p)

        probe = ProbePlayer(None, base)
        # 需要 _enc 在作用域内
        g.strat = probe
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue

    n = stat['targeted_decisions']
    multi = stat['multi_target']
    div = stat['divergent']
    print(f"===== 分歧率检查（{args.games}局）=====")
    print(f"需要目标的决策 {n} | 其中多合法目标 {multi} ({100*multi/max(1,n):.0f}%)")
    if n == 0:
        print("无目标决策样本——对照无效，需换构造")
        return
    print(f"taskc 与座位序分歧: {div} ({100*div/max(1,n):.0f}%)")
    print(f"（仅多目标决策内分歧率: {100*div/max(1,multi):.0f}%）")
    for ex in examples:
        print(f"  样例: 牌={ex[0]} 合法={ex[1]} 座位序选={ex[2]} taskc选={ex[3]}")
    print(f"\n判据: ")
    if multi < 0.5 * n:
        print(f"  多目标占比仅 {100*multi/max(1,n):.0f}% → 实验可能无效（多数单目标）")
    if div / max(1, multi) < 0.1:
        print("  分歧率<10% → 实验无效（两法选同目标），重做对照")
    elif div / max(1, multi) < 0.4:
        print("  分歧 20-40% → 有效但'目标不重要'成立")
    else:
        print("  分歧>40% → 有效且结论强，方案 A 划掉")


if __name__ == '__main__':
    main()