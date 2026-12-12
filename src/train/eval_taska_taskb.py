# -*- coding: utf-8 -*-
"""
src/train/eval_taska_taskb.py — 三数端到端评估（v2：同记录双编码）

对 data_v10/source_full.jsonl 的 val（任务A 同源同切分）里每一条"真实出牌"
记录（chooseToUse + result.cards 单张），分别：
  - 任务A：用 data_v10 词表编码（deploy）→ 判出/不出
  - 任务B：用 taskb 词表编码（tokenizer.build 同款）→ masked 选牌
同一条记录天然对齐，无需跨文件匹配。

三数:
  1) 任务A（真实出牌样本上判出率）
  2) 任务B top-1（条件于 A 判对）/ top-3
  3) 端到端（A 判出 且 B top-1 选对）
"""
import json
import os
import random
import sys
import collections

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_val_records():
    """source_full val（seed=7, 5% gid），仅 chooseToUse 且单张出牌。"""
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
        if r.get('gid') not in val_gids:
            continue
        if r.get('kind') != 'chooseToUse':
            continue
        cards = (r.get('result') or {}).get('cards') or []
        if len(cards) == 1:
            out.append(r)
    return out


def card_name(c):
    if isinstance(c, dict):
        return c.get('name', '?')
    import re
    m = re.match(r'^([a-zA-Z_]+?)', str(c))
    return m.group(1) if m else str(c)[:10]


def main():
    from src.deploy import DeployModel
    from src.train.model_taskb import TaskBModel
    from src.tok.tokenizer import Tokenizer

    dm = DeployModel('data_v10', use_value=False)          # 任务A V11
    vocab_b = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    itos_b = {v: k for k, v in vocab_b.items()}
    mb = TaskBModel(len(vocab_b)).cuda()
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location='cpu'))
    mb.eval()

    # 任务B tokenizer（用与 build_taskb 同款 build 的词表）
    tb = Tokenizer(vocab_b)

    recs = load_val_records()
    print(f"val 真实出牌记录（source_full, gid切分）: {len(recs)}")

    n_total = 0
    a_ok = b1_ok = b3_ok = e2e = 0
    a_and_b1 = 0   # A判对 且 B top-1 选对
    per_name = collections.defaultdict(lambda: [0, 0])
    for rec in recs:
        n_total += 1
        # ---- 任务A：判出/不出 ----
        d = dm.decide(rec)
        a_correct = d['play']
        if a_correct:
            a_ok += 1
        # ---- 任务B：编码 + 选牌 ----
        # 任务B 需要 legal_mask（engine can_use）→ 从 source 记录重建
        st = rec.get('state') or {}
        from engine.verify_replay import ReplayCheck
        from src.tok.build_taskb import sort_hand, legality_mask
        hand_sorted = sort_hand(list(st.get('hand') or []))
        try:
            vf = ReplayCheck(mode='normal')
            g = vf.rebuild_game(st)
            actor = next(p for p in g.players if p.seat == getattr(g, 'actor_seat', 0))
            legal = legality_mask(g, actor, hand_sorted)
        except Exception:
            legal = [1] * len(hand_sorted)
        # 编码（用 taskb 词表的 Tokenizer）
        ids, hand_pos, _ = tb.encode_state_detailed(rec)
        t = torch.tensor(ids).unsqueeze(0).cuda()
        n = len(ids)
        m = torch.zeros(1, n, dtype=torch.bool).cuda(); m[0, :n] = True
        max_h = 24
        hp = torch.full((1, max_h), -1, dtype=torch.long).cuda()
        lm = torch.zeros((1, max_h), dtype=torch.long).cuda()
        k = min(len(hand_pos), max_h)
        hp[0, :k] = torch.tensor(hand_pos[:k])
        lm[0, :k] = torch.tensor(legal[:k])
        with torch.no_grad():
            logits = mb(t, m, hp, lm)
            p1 = logits.argmax(-1).item()
            _, tk = logits.topk(3, dim=-1)
        # label（真实出的牌在排序后手牌的位置）
        nm, _ = card_name((rec.get('result') or {}).get('cards')[0]), None
        # 用 build_taskb 的匹配逻辑找 label_pos
        from src.tok.build_taskb import parse_card_str
        c0 = (rec.get('result') or {}).get('cards')[0]
        nm0, num0, suit0 = parse_card_str(c0)
        name2idx = collections.defaultdict(list)
        for i, h in enumerate(hand_sorted):
            name2idx[h.get('name')].append(i)
        cand = [i for i in name2idx.get(nm0, []) if (num0 is None or hand_sorted[i].get('number') == num0)]
        if not cand:
            continue  # viewAs 或无法匹配
        lp = cand[0]
        b1 = (p1 == lp)
        b3 = (lp in tk[0].tolist())
        if b1: b1_ok += 1
        if b3: b3_ok += 1
        if a_correct and b1:
            a_and_b1 += 1
            e2e += 1
        per_name[nm0][0] += int(b1)
        per_name[nm0][1] += 1

    print(f"\n===== 三数端到端评估（{n_total} 条真实出牌）=====")
    print(f"任务A（判出率）        : {100*a_ok/max(1,n_total):.1f}%")
    print(f"任务B top-1（A判对时） : {100*a_and_b1/max(1,a_ok):.1f}%  top-3(全部): {100*b3_ok/max(1,n_total):.1f}%")
    print(f"端到端（A判出+选对）   : {100*e2e/max(1,n_total):.1f}%  ← 真实水平")
    print(f"A×B 乘积参考          : {100*(a_ok/max(1,n_total))*(a_and_b1/max(1,a_ok)):.1f}%")
    if abs(100*e2e/max(1,n_total) - 100*(a_ok/max(1,n_total))*(a_and_b1/max(1,a_ok))) > 5:
        print("⚠️ 端到端明显低于 A×B → 串联有系统性问题，停下查")
    print(f"\n分牌型 top-1（样本>=10）:")
    for nm, (c, t) in sorted(per_name.items(), key=lambda x: -x[1][1]):
        if t >= 10:
            print(f"  {nm:<12} {100*c/t:5.1f}%  (n={t})")


if __name__ == '__main__':
    main()