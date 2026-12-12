# -*- coding: utf-8 -*-
"""top-1 毒偏置诊断（用户框架）：三数 + 置信度分布。

数据：data_v10_taskb/val.jsonl（任务B val，有教师标签 label_name）。
统计：
  1. top-1 与教师一致率
  2. top-3 包含教师的比例
  3. top-1 牌型分布 vs 教师牌型分布
  4. top-1 概率分布（>0.9 过度确信 / 0.4-0.6 犹豫）
判据：top-1 一致 60% + top-3 含 95% → 排序错；90%/95% → top-1 没问题；
      top-1 牌型偏某类（如装备）→ 系统性偏置。
用法: python engine/diag_top1.py
"""
import json
import os
import sys
import collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

OFFENSE = {'sha','juedou','huogong','nanman','wanjian','guohe','shunshou','tiesuo','lebu','bingliang'}
SUPPORT = {'zhuge','qinggang','zhangba','qinglong','guanshi','fangtian','qilin','hanbing','ci','zhuque','guding','baiyin','dilu','chitu','jueying','hualiu','muniu','zi','tengjia','bagua','renwang','dawan','shandian','wuzhong','tao','shan','jiu','wuxie','wugu','taoyuan'}


def ctype(nm):
    if nm in OFFENSE:
        return '进攻'
    if nm in SUPPORT:
        return '辅助'
    return '进攻' if nm in ('sha', 'nanman', 'wanjian', 'juedou', 'huogong') else '辅助'


def main():
    import torch
    from src.train.model_taskb import TaskBModel
    from src.tok.tokenizer_v13 import Tokenizer

    items = []
    with open(os.path.join(ROOT, 'data_v10_taskb', 'val.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    print(f"val 样本: {len(items)}")

    vocab = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    mb = TaskBModel(len(vocab))
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location='cpu'))
    mb.eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mb = mb.to(dev)
    tb = Tokenizer(vocab)

    top1_agree = top3_contain = n = 0
    top1_types = collections.Counter()
    teacher_types = collections.Counter()
    conf_hist = collections.Counter()   # top-1 概率桶
    detail = []

    for it in items:
        hand_cards = it.get('hand_cards') or []
        label_pos = it['label_pos']
        teacher = it['label_name']
        teacher_types[ctype(teacher)] += 1
        t = torch.tensor(it['tokens']).unsqueeze(0).to(dev)
        nlen = len(it['tokens'])
        hp = torch.full((1, 24), -1, dtype=torch.long).to(dev)
        k = min(len(it['hand_pos']), 24)
        hp[0, :k] = torch.tensor(it['hand_pos'][:k]).to(dev)
        lm = torch.ones((1, 24), dtype=torch.long).to(dev)
        with torch.no_grad():
            logits = mb(t, torch.ones(1, nlen, dtype=torch.bool).to(dev), hp, lm)
        prob = logits.softmax(-1)[0]
        top1 = logits[0].argmax(-1).item()
        top1_prob = prob[top1].item()
        conf_hist['>0.9' if top1_prob > 0.9 else ('0.4-0.6' if 0.4 <= top1_prob <= 0.6 else '其他')] += 1
        # top-3（含等价牌名）
        _, topk = logits[0].topk(3)
        top1_ok = top1 == label_pos
        if top1_ok:
            top1_agree += 1
        top3_names = {hand_cards[i][0] for i in topk.tolist() if i < len(hand_cards)}
        if teacher in top3_names:
            top3_contain += 1
        if top1 < len(hand_cards):
            top1_types[ctype(hand_cards[top1][0])] += 1
        if len(detail) < 5 and not top1_ok and top1 >= 0.9:
            detail.append((teacher, hand_cards[top1][0] if top1 < len(hand_cards) else '?', round(top1_prob, 2)))
        n += 1

    print(f"\n===== top-1 毒偏置诊断（{n} 条 val）=====")
    print(f"[1] top-1 与教师一致率: {100*top1_agree/n:.0f}%")
    print(f"[2] top-3 包含教师: {100*top3_contain/n:.0f}%")
    print(f"[3] 牌型分布: top-1 {dict(top1_types)} vs 教师 {dict(teacher_types)}")
    print(f"[4] top-1 置信度: {dict(conf_hist)}")
    print(f"\n高置信但选错的样例: {detail}")
    if top1_agree / n < 0.85 and top3_contain / n > 0.9:
        print("→ 判据: 模型知道答案在候选里但排序错了（top-1 一致低 + top-3 含高）")
    elif top1_agree / n > 0.9:
        print("→ 判据: top-1 没问题，是别的原因")


if __name__ == '__main__':
    main()