# -*- coding: utf-8 -*-
"""engine/p102_compare.py —— 训练前后决策分布对比（旁证：动作是否实质变化）

同批 seed 分别用两个模型跑，比较：
  - decisions 数是否不同（局面是否分叉）
  - 首个决策选的牌 tag 是否不同（动作层差异）
  - seat0 胜负是否不同（赛制层差异）
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p102_douzero import QNet, SelfPlayPolicy, state_dict_for
from src.tok.tokenizer import Tokenizer


def load_tok():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    recs = []
    with open(os.path.join(root, 'bot', 'dataset.jsonl'), encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3000:
                break
            recs.append(json.loads(line))
    return Tokenizer.build(recs)


class RecPolicy(SelfPlayPolicy):
    """记录每决策选中牌名，供对比。"""

    def __init__(self, *a, picks=None, **kw):
        super().__init__(*a, **kw)
        self.picks = picks if picks is not None else []

    def use_phase_action(self, game, p):
        before = len(self.trace)
        r = super().use_phase_action(game, p)
        if len(self.trace) > before and getattr(p, 'seat', -1) == 0:
            tr = self.trace[-1]
            self.picks.append({'seat': p.seat, 'act': tr['chosen'], 'n': len(tr['act_feats'])})
        return r


def run_one(seed, tok, model, temp=1.0):
    rng = random.Random(seed)
    picks = []
    trace = []
    pol = RecPolicy(rng=rng, tok=tok, model=model, temp=temp, trace=trace, picks=picks)
    game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
    res = game.run_full_game(max_rounds=200)
    me = None
    for pl in game.players:
        if getattr(pl, 'seat', -1) == 0:
            me = pl
            break
    ident = getattr(me, 'identity', None)
    return {
        'seed': seed, 'identity': ident, 'winner': res.get('winner'),
        'decisions': len(trace), 'seat0_picks': picks,
        'won': (res.get('winner') == ident) if res.get('winner') is not None else None,
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    tok = load_tok()
    vocab = max(tok.vocab.values()) + 1

    def load(p):
        m = QNet(vocab)
        m.load_state_dict(torch.load(p, map_location='cpu'))
        m.eval()
        return m

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
    m_rand = load(os.path.join(out, 'dz_random.pt'))
    m_tr = load(os.path.join(out, 'dz_10000.pt'))

    diffs_dec = 0
    diffs_first_act = 0
    diffs_win = 0
    rows = []
    for i in range(n):
        a = run_one(i, tok, m_rand, temp=1.0)
        b = run_one(i, tok, m_tr, temp=1.0)
        if a['decisions'] != b['decisions']:
            diffs_dec += 1
        fa = a['seat0_picks'][0]['act'] if a['seat0_picks'] else None
        fb = b['seat0_picks'][0]['act'] if b['seat0_picks'] else None
        if fa != fb:
            diffs_first_act += 1
        if a['won'] != b['won']:
            diffs_win += 1
        rows.append({'seed': i, 'rand': {k: a[k] for k in ('identity', 'winner', 'decisions', 'won')},
                     'trained': {k: b[k] for k in ('identity', 'winner', 'decisions', 'won')},
                     'first_act': [fa, fb]})

    print('===== 训练前后决策对比（同批 seed, temp=1.0）=====')
    print(f'局数={n}')
    print(f'decisions 不同局数: {diffs_dec}/{n} ({100*diffs_dec/n:.0f}%)')
    print(f'首个决策动作不同: {diffs_first_act}/{n} ({100*diffs_first_act/n:.0f}%)')
    print(f'胜负不同局数: {diffs_win}/{n} ({100*diffs_win/n:.0f}%)')
    with open(os.path.join(out, 'p102_compare.json'), 'w', encoding='utf-8') as f:
        json.dump({'n': n, 'diff_decisions': diffs_dec, 'diff_first_act': diffs_first_act,
                   'diff_win': diffs_win, 'rows': rows}, f, ensure_ascii=False, indent=1)
    print('saved p102_compare.json')


if __name__ == '__main__':
    main()
