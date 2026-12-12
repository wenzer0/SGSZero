# -*- coding: utf-8 -*-
"""端到端三数评估 v2：严格 + 等价 两口径同批对比。

rename: eval_taska_taskb.py 的等价升级版。
端到端（等价口径）= A判出 且（B选到 label 同名牌，任意副本）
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
    from src.tok.tokenizer import Tokenizer
    from src.tok.build_taskb import parse_card_str, sort_hand, legality_mask
    from engine.verify_replay import ReplayCheck

    dm = DeployModel('data_v10', use_value=False)
    # 独立无懈子模型（_wuxie/响应场景专用）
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

    recs = load_val_records()
    print(f"val 真实出牌 {len(recs)} 条")

    # 全局三数（严格 + 等价）
    G = {'n': 0, 'a': 0, 'ab_str': 0, 'ab_eq': 0}
    per = collections.defaultdict(lambda: [0, 0, 0, 0])  # name -> [str_ok, eq_ok, total, a_ok]
    for rec in recs:
        st = rec.get('state') or {}
        res = rec.get('result') or {}
        cards = res.get('cards') or []
        c0 = cards[0]
        G['n'] += 1
        ev = (rec.get('state') or {}).get('event') or ''
        if ev in ('_wuxie',):
            # 无懈响应：走独立子模型
            ids_a, _, _ = tok_a.encode_state_detailed(rec)
            t_a = torch.tensor(ids_a).unsqueeze(0).cuda()
            na = len(ids_a)
            sp_a = torch.tensor([ids_a.index(vocab_a['[SELF]'])]).cuda()
            with torch.no_grad():
                la = wm(t_a, torch.ones(1, na, dtype=torch.bool).cuda(), sp_a)
            a_ok = la.softmax(-1)[0, 1].item() >= 0.5
        else:
            a_ok = dm.decide(rec)['play']
        if a_ok:
            G['a'] += 1
        hand_sorted = sort_hand(list(st.get('hand') or []))
        nm0, num0, _ = parse_card_str(c0)
        name2idx = collections.defaultdict(list)
        for i, h in enumerate(hand_sorted):
            name2idx[h.get('name')].append(i)
        cand = [i for i in name2idx.get(nm0, []) if (num0 is None or hand_sorted[i].get('number') == num0)]
        if not cand:
            continue
        lp = cand[0]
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
        str_ok = (p1 == lp)
        eq_ok = (p1 < len(hand_sorted) and hand_sorted[p1].get('name') == nm0)
        # 端到端 = A判出 且 B选对（严格/等价两个口径）
        if a_ok and str_ok:
            G['ab_str'] += 1
        if a_ok and eq_ok:
            G['ab_eq'] += 1
        nm = card_name(c0)
        per[nm][0] += int(a_ok and str_ok)
        per[nm][1] += int(a_ok and eq_ok)
        per[nm][2] += 1
        per[nm][3] += int(a_ok)

    print(f"\n===== 全局三数（严格 vs 等价）=====")
    print(f"任务A 判出率      : {100*G['a']/G['n']:.1f}%")
    print(f"端到端·严格(位置) : {100*G['ab_str']/G['n']:.1f}%")
    print(f"端到端·等价(牌名) : {100*G['ab_eq']/G['n']:.1f}%  ← 等价口径（副本不算错）")
    print(f"任务B 条件A·等价   : {100*G['ab_eq']/max(1,G['a']):.1f}%")

    print(f"\n分牌型端到端（严格 vs 等价, n>=10，等价最弱在前）:")
    rows = [(nm, e, t) for nm, (s, e, t, aok) in per.items() if t >= 10]
    rows.sort(key=lambda x: x[1] / max(1, x[2]))
    for nm, e, t in rows:
        s = per[nm][0]
        print(f"  {nm:<10} 严格 {100*s/t:5.1f}%  →  等价 {100*e/t:5.1f}%  (n={t})")


if __name__ == '__main__':
    main()