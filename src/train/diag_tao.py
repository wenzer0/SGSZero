# -*- coding: utf-8 -*-
"""tao 诊断：等价 top-1 + 端到端分牌型 + tao 手牌桃张数分布（15分钟限时单次）"""
import json
import os
import random
import re
import sys
import collections

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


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


def card_name(c):
    if isinstance(c, dict):
        return c.get('name', '?')
    m = re.match(r'^([a-zA-Z_]+?)', str(c))
    return m.group(1) if m else str(c)[:10]


def main():
    from src.deploy import DeployModel
    from src.train.model_taskb import TaskBModel
    from src.tok.tokenizer import Tokenizer
    from src.tok.build_taskb import parse_card_str, sort_hand, legality_mask
    from engine.verify_replay import ReplayCheck

    dm = DeployModel('data_v10', use_value=False)
    vocab_b = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    mb = TaskBModel(len(vocab_b)).cuda()
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location='cpu'))
    mb.eval()
    tb = Tokenizer(vocab_b)

    recs = load_val_records()
    print(f"val 真实出牌 {len(recs)} 条", flush=True)

    # 收集：严格 top1、牌名等价 top1、端到端、按牌型
    strict = collections.defaultdict(lambda: [0, 0])   # name -> [correct, total]
    eq = collections.defaultdict(lambda: [0, 0])       # 牌名等价
    e2e = collections.defaultdict(lambda: [0, 0])      # A判出且严格选对
    tao_hands = []   # tao 预测时 手牌桃张数
    for rec in recs:
        st = rec.get('state') or {}
        hand = list(st.get('hand') or [])
        hand_sorted = sort_hand(hand)
        res = rec.get('result') or {}
        cards = res.get('cards') or []
        c0 = cards[0]
        nm0, num0, _ = parse_card_str(c0)
        # label 位置
        name2idx = collections.defaultdict(list)
        for i, h in enumerate(hand_sorted):
            name2idx[h.get('name')].append(i)
        cand = [i for i in name2idx.get(nm0, []) if (num0 is None or hand_sorted[i].get('number') == num0)]
        if not cand:
            continue
        lp = cand[0]

        # 任务A
        d = dm.decide(rec)
        a_ok = d['play']

        # 合法性 mask
        try:
            vf = ReplayCheck(mode='normal')
            g = vf.rebuild_game(st)
            actor = next(p for p in g.players if p.seat == getattr(g, 'actor_seat', 0))
            legal = legality_mask(g, actor, hand_sorted)
        except Exception:
            legal = [1] * len(hand_sorted)

        # 编码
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
        pp = p1
        pred_card = hand_sorted[pp] if pp < len(hand_sorted) else None

        strict[nm0][1] += 1
        eq[nm0][1] += 1
        e2e[nm0][1] += 1
        if pp == lp:
            strict[nm0][0] += 1
            if a_ok:
                e2e[nm0][0] += 1
        # 牌名等价：预测位置的牌名 == label 牌名
        if pred_card is not None and pred_card.get('name') == nm0:
            eq[nm0][0] += 1

        # tao 手牌桃张数（无论预测对错都存在这里）
        if nm0 == 'tao':
            n_tao = sum(1 for h in hand_sorted if h.get('name') == 'tao')
            tao_hands.append((n_tao, pp == lp))

    # 输出
    print("\n===== 1) tao：严格 top-1 vs 等价 top-1 =====")
    st = strict.get('tao', [0, 0]); eqv = eq.get('tao', [0, 0])
    print(f"tao 严格 top-1: {100*st[0]/max(1,st[1]):.1f}% ({st[0]}/{st[1]})")
    print(f"tao 等价 top-1: {100*eqv[0]/max(1,eqv[1]):.1f}% ({eqv[0]}/{eqv[1]})")
    if eqv[1] and 100*eqv[0]/eqv[1] > 75:
        print("→ >75% 假警报：红线来自等价动作（选错副本），模型学会了")
    elif eqv[1] and 100*eqv[0]/eqv[1] >= 60:
        print("→ 60-75% 已知限制：样本47条撑不起结论，等数据多再看")
    else:
        print("→ <60% 真问题：需查特征（该救队友 vs 该留桃）")

    print("\n===== 2) tao 手牌桃张数分布 =====")
    dist = collections.Counter(n for n, _ok in tao_hands)
    for n_tao in sorted(dist):
        wrong = sum(1 for n2, ok in tao_hands if n2 == n_tao and not ok)
        print(f"  手牌 {n_tao} 张桃: {dist[n_tao]} 条（预测错 {wrong}）")
    if tao_hands:
        multi = sum(1 for n, _ in tao_hands if n >= 2)
        print(f"  结论: 多张桃 {multi}/{len(tao_hands)} 条 ({100*multi/len(tao_hands):.0f}%)")

    print("\n===== 3) 端到端分牌型（A判出 且 严格选对，全部样本分母）=====")
    for nm in ['tao', 'sha', 'shan', 'guohe', 'wuzhong', 'tiesuo', 'shunshou',
               'wuxie', 'jiu', 'juedou', 'nanman', 'lebu', 'huogong']:
        c, t = e2e.get(nm, [0, 0])
        if t >= 10:
            print(f"  {nm:<10} 端到端 {100*c/t:5.1f}%  (n={t})")


if __name__ == '__main__':
    main()