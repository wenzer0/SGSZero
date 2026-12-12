# -*- coding: utf-8 -*-
"""A×B×C 三数端到端评估。

对 val 真实出牌记录（chooseToUse, 单张出牌）:
  - 任务A（V13+无懈子模型）: 判"出/不出"（wuxie 走子模型）
  - 任务B（taskb_model）: 选出牌的牌名（等价口径）
  - 任务C（taskc_model）: 若出牌带目标, 从合法目标里选目标
三数:
  A 判出率 / B 条件A·等价 / C 条件A+B / 端到端（A判出 且 B选对 且 C选对）
"""
import json
import os
import random
import sys
import collections
import re

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def card_name(c):
    if isinstance(c, dict):
        return c.get('name', '?')
    m = re.match(r'^([a-zA-Z_]+?)(\d+|x)', str(c))
    return m.group(1) if m else str(c)[:10]


def load_val_records():
    rows = []
    with open(os.path.join(ROOT, 'data_v10', 'source_full.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    gids = sorted({r.get('gid') for r in rows})
    rng = random.Random(7)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * 0.05))
    val_gids = set(gids[:n_val])
    out = []
    for r in rows:
        if r.get('gid') not in val_gids or r.get('kind') != 'chooseToUse':
            continue
        cards = (r.get('result') or {}).get('cards') or []
        if len(cards) == 1:
            out.append(r)
    return out


def main():
    from src.deploy import DeployModel
    from src.train.model_taskb import TaskBModel
    from src.train.model_taskc import TaskCModel
    from src.tok.tokenizer import Tokenizer
    from src.tok.build_taskb import parse_card_str, sort_hand, legality_mask
    from engine.verify_replay import ReplayCheck

    dm = DeployModel('data_v10', use_value=False)
    # 独立无懈子模型（_wuxie 场景专用）
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab_a = D.load_vocab()
    from src.tok.tokenizer import Tokenizer as TokA
    tok_a = TokA(vocab_a)
    from src.train.train_wuxie import SmallWuxieNet
    wm = SmallWuxieNet(len(vocab_a))
    wm.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10', 'wuxie_model.pt'), map_location='cpu'))
    wm.eval(); wm = wm.cuda()
    vocab_b = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    mb = TaskBModel(len(vocab_b)).cuda()
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location='cpu'))
    mb.eval()
    tb = Tokenizer(vocab_b)

    vocab_c = json.load(open(os.path.join(ROOT, 'data_v10_taskc', 'vocab.json'), encoding='utf-8'))
    mc = TaskCModel(len(vocab_c)).cuda()
    mc.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskc', 'taskc_model.pt'),
                                  map_location='cpu'))
    mc.eval()
    tc = Tokenizer(vocab_c)

    recs = load_val_records()
    print(f"val 真实出牌 {len(recs)} 条")

    G = {'n': 0, 'a': 0, 'ab': 0, 'abc_tgt': 0, 'abc_nontgt': 0, 'abc': 0}
    for rec in recs:
        st = rec.get('state') or {}
        res = rec.get('result') or {}
        cards = res.get('cards') or []
        targets = res.get('targets') or []
        G['n'] += 1
        # A
        ev = (rec.get('state') or {}).get('event') or ''
        if ev in ('_wuxie',):
            ids_a, _, _ = tok_a.encode_state_detailed(rec)
            t_a = torch.tensor(ids_a).unsqueeze(0).cuda(); na = len(ids_a)
            with torch.no_grad():
                la = wm(t_a, torch.ones(1, na, dtype=torch.bool).cuda(),
                        torch.tensor([ids_a.index(vocab_a['[SELF]'])]).cuda())
            a_ok = la.softmax(-1)[0, 1].item() >= 0.5
        else:
            a_ok = dm.decide(rec)['play']
        if a_ok:
            G['a'] += 1
        else:
            continue  # A 不出 → 端到端断
        # B（等价口径）
        hand_sorted = sort_hand(list(st.get('hand') or []))
        c0 = cards[0]
        nm0, num0, _ = parse_card_str(c0)
        name2idx = collections.defaultdict(list)
        for i, h in enumerate(hand_sorted):
            name2idx[h.get('name')].append(i)
        cand = [i for i in name2idx.get(nm0, []) if (num0 is None or hand_sorted[i].get('number') == num0)]
        if not cand:
            continue
        try:
            vf = ReplayCheck(mode='normal')
            g = vf.rebuild_game(st)
            actor = next(p for p in g.players if p.seat == getattr(g, 'actor_seat', 0))
            legal = legality_mask(g, actor, hand_sorted)
        except Exception:
            legal = [1] * len(hand_sorted)
        ids, hp, _ = tb.encode_state_detailed(rec)
        t = torch.tensor(ids).unsqueeze(0).cuda()
        n = len(ids)
        hpt = torch.full((1, 24), -1, dtype=torch.long).cuda()
        lmt = torch.zeros((1, 24), dtype=torch.long).cuda()
        k = min(len(hp), 24)
        hpt[0, :k] = torch.tensor(hp[:k])
        lmt[0, :k] = torch.tensor(legal[:k])
        with torch.no_grad():
            p1 = mb(t, torch.ones(1, n, dtype=torch.bool).cuda(), hpt, lmt).argmax(-1).item()
        b_ok = (p1 < len(hand_sorted) and hand_sorted[p1].get('name') == nm0)
        if b_ok:
            G['ab'] += 1
        else:
            continue  # B 选错 → 端到端断（不查 C）
        # C（若出牌带目标）
        others = [(o.get('name')) for o in st.get('others') or []]
        if targets and targets[0] in others:
            # C 编码 + 目标选择
            lm = torch.zeros(2, dtype=torch.long)
            try:
                vf = ReplayCheck(mode='normal')
                g = vf.rebuild_game(st)
                actor = next(p for p in g.players if p.seat == getattr(g, 'actor_seat', 0))
                for i, on in enumerate(others[:2]):
                    tp = next((q for q in g.players if q.name == on), None)
                    card = Card0(c0)
                    if tp and g.can_use(actor, card, [tp], as_card=card)[0]:
                        lm[i] = 1
            except Exception:
                lm[:len(others)] = 1
            ids_c, _, _ = tc.encode_state_detailed(rec)
            t_c = torch.tensor(ids_c).unsqueeze(0).cuda()
            n_c = len(ids_c)
            lt = lm.unsqueeze(0).cuda()
            with torch.no_grad():
                pc = mc(t_c, torch.ones(1, n_c, dtype=torch.bool).cuda(),
                        torch.tensor([ids_c.index(vocab_c['[SELF]'])]).cuda(), lt).argmax(-1).item()
            # 真实目标在 others 的位置
            true_pos = others.index(targets[0])
            c_ok = (pc == true_pos)
            G['abc_tgt'] += 1
            if c_ok:
                G['abc'] += 1
        else:
            G['abc_nontgt'] += 1
            G['abc'] += 1  # 无目标出牌（装备/无中）C 自动通过

    n = G['n']
    c_real = G['abc_tgt']  # 真正做目标选择的样本（A+B 通过后有目标）
    # C 真实选对率：只有目标样本里 C 选对的（端到端有目标部分 - 无目标自动部分）
    c_on_tgt = G['abc'] - G['abc_nontgt']
    print(f"\n===== A×B×C 三数（{n} 条真实出牌）=====")
    print(f"任务A 判出率        : {100*G['a']/n:.1f}%")
    print(f"任务B 条件A·等价    : {100*G['ab']/max(1,G['a']):.1f}%")
    print(f"任务C 条件A+B·选择  : {100*c_on_tgt/max(1,c_real):.1f}%  ← 只算有目标样本（真实选择）")
    print(f"  有目标样本(C做选择): {c_real} | C 选对 {c_on_tgt}")
    print(f"  无目标样本(自动过): {G['abc_nontgt']}")
    print(f"端到端(A+B+C)        : {100*G['abc']/n:.1f}%  ← 真实水平")


def Card0(c):
    from engine.cards import Card
    return Card(card_name(c), 'spade', 1)


if __name__ == '__main__':
    main()