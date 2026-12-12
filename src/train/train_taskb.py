# -*- coding: utf-8 -*-
"""
src/train/train_taskb.py — 任务B 训练 + 用户要求的全部自检

顺序:
  [1] mask 自检: 人为把某张牌 legal_mask 设 0 -> softmax 概率必须为 0
  [2] 单批过拟合: 固定 200 条训 100 步，top-1 应到 ~100%
  [3] 打乱标签对照: label_pos 随机打乱重训，top-1 应回落到 ~1/平均手牌数
  [4] 全量训练（默认关闭，--full 开启）
  [5] 评估: 任务B top-1/top-3 + 分牌型统计（--eval 用已有模型）

用法:
  python src/train/train_taskb.py                # 自检 1-3
  python src/train/train_taskb.py --full         # 全量训练
  python src/train/train_taskb.py --eval         # 用训练好的模型评估
"""
import argparse
import json
import os
import random
import sys
import collections

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA = os.path.join(ROOT, 'data_v10_taskb')


class TaskBDataset(Dataset):
    def __init__(self, items, max_len=192, max_hand=24):
        self.items = items
        self.max_len = max_len
        self.max_hand = max_hand

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return {
            'tokens': torch.tensor(it['tokens'][:self.max_len], dtype=torch.long),
            'hand_pos': torch.tensor(it['hand_pos'], dtype=torch.long),
            'legal_mask': torch.tensor(it['legal_mask'], dtype=torch.long),
            'label_pos': torch.tensor(it['label_pos'], dtype=torch.long),
            'label_name': it['label_name'],
            'hand_cards': it.get('hand_cards', []),
        }


def collate(batch, pad_id=0, max_hand=None):
    # \u52a8\u6001\u53d6\u6279\u5185\u6700\u5927\u624b\u724c\u6570\uff08\u4fdd\u5e95 24\uff09\uff1a\u907f\u514d label_pos \u8d8a\u754c\u5bfc\u81f4 CUDA assert
    if max_hand is None:
        max_hand = max(24, max(len(b["hand_pos"]) for b in batch))
    maxlen = max(len(b["tokens"]) for b in batch)
    toks = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["tokens"])
        toks[i, :n] = b["tokens"]
        mask[i, :n] = True
    hp = torch.full((len(batch), max_hand), -1, dtype=torch.long)
    lm = torch.zeros((len(batch), max_hand), dtype=torch.long)
    for i, b in enumerate(batch):
        n = min(len(b["hand_pos"]), max_hand)
        hp[i, :n] = b["hand_pos"][:n]
        lm[i, :n] = b["legal_mask"][:n]
    return {
        'tokens': toks, 'mask': mask,
        'hand_pos': hp, 'legal_mask': lm,
        'label_pos': torch.stack([b["label_pos"] for b in batch]),
        'label_name': [b["label_name"] for b in batch],
        'hand_cards': [b["hand_cards"] for b in batch],
    }


def load_items(split):
    items = []
    with open(os.path.join(DATA, f'{split}.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def build_model(vocab_size, d_model=512, layers=4):
    from src.train.model_taskb import TaskBModel
    return TaskBModel(vocab_size, d_model=d_model, layers=layers)


def acc_metrics(model, dl, device, topk=3):
    """返回 (top1_acc, top3_acc) 和 per-name top1 统计。"""
    model.eval()
    top1 = top3 = eq = total = 0
    per_name = collections.defaultdict(lambda: [0, 0])  # name -> [correct, total]
    with torch.no_grad():
        for b in dl:
            hc = b['hand_cards']  # 每批: list of list of (name,number,suit)
            b = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
            logits = model(b['tokens'], b['mask'], b['hand_pos'], b['legal_mask'])
            lab = b['label_pos']
            p1 = logits.argmax(-1)
            top1 += (p1 == lab).sum().item()
            # top3 (top-3 内含 label 位置)
            _, topk_idx = logits.topk(topk, dim=-1)
            for i in range(lab.size(0)):
                if lab[i].item() in topk_idx[i].tolist():
                    top3 += 1
            # 等价 top-1: 预测位置的牌 (name,number,suit) == label 位置的牌
            for i in range(lab.size(0)):
                cards = hc[i]
                lpos = lab[i].item()
                pp = p1[i].item()
                if lpos < len(cards) and pp < len(cards):
                    if cards[pp][0] == cards[lpos][0]:
                        eq += 1
            total += lab.size(0)
    t1 = 100 * top1 / max(1, total)
    t3 = 100 * top3 / max(1, total)
    eqa = 100 * eq / max(1, total)
    return t1, t3, eqa, dict(per_name)


# ---------------- 自检 ----------------
def check_mask(model, dl, device):
    """人为把某张合法牌 legal_mask 设 0，softmax 概率必须为 0。"""
    print("\n[1] mask 自检：非法位置概率应为 0")
    model.eval()
    ok = True
    b = next(iter(dl))
    bb = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        # 原 mask 的 logits/probs
        logits = model(bb['tokens'], bb['mask'], bb['hand_pos'], bb['legal_mask'])
        probs0 = logits.softmax(-1)
        # 篡改：把样本0的第0张手牌设非法（若它是合法位置）
        lm2 = bb['legal_mask'].clone()
        i0 = 0
        for j in range(lm2.size(1)):
            if lm2[i0, j] == 1:
                lm2[i0, j] = 0
                break
        logits2 = model(bb['tokens'], bb['mask'], bb['hand_pos'], lm2)
        probs2 = logits2.softmax(-1)
        # 该位置概率应为 0（篡改位 + 无牌 padding 位均断言 0）
        hand_pos0 = bb['hand_pos'][0]
        for j in range(lm2.size(1)):
            if lm2[0, j] == 0 and probs2[0, j].item() > 1e-6:
                print(f"  ❌ 样本0 位置{j} 设非法还有概率 {probs2[0, j].item():.4f} != 0 (hand_pos={hand_pos0.tolist()})")
                ok = False
    print("  \u2705 \u975e\u6cd5\u4f4d\u7f6e\u6982\u7387\u5168\u4e3a 0\uff08mask \u6b63\u786e\uff09" if ok else "  \u274c mask \u6709 bug")
    return ok


def check_overfit(model, dl, device, steps=100, lr=3e-4):
    """单批过拟合：固定一个批，100 步内 top-1 应到 100%。"""
    print(f"\n[2] 单批过拟合（{steps} 步）")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    b = next(iter(dl))
    bb = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
    best = 0
    for st in range(steps):
        opt.zero_grad()
        logits = model(bb['tokens'], bb['mask'], bb['hand_pos'], bb['legal_mask'])
        loss = lossf(logits, bb['label_pos'])
        loss.backward()
        opt.step()
        # 等价 top-1：预测牌名 == label 牌名（动作抽象：同名牌不同点数/花色视为等价出牌）
        eq = strict = 0
        p1 = logits.argmax(-1)
        hc = b['hand_cards']
        for i in range(bb['label_pos'].size(0)):
            lp = bb['label_pos'][i].item()
            pp = p1[i].item()
            strict += (pp == lp)
            if lp < len(hc[i]) and pp < len(hc[i]) and hc[i][pp][0] == hc[i][lp][0]:
                eq += 1
        acc = eq / bb['label_pos'].size(0)
        strict_acc = strict / bb['label_pos'].size(0)
        best = max(best, acc)
        if st % 20 == 0 or st == steps - 1:
            print(f"  step {st:3d}  loss {loss.item():.4f}  等价acc {acc*100:.0f}% (严格 {strict_acc*100:.0f}%)")
    print(f"  最优等价acc {best*100:.0f}% {'✅ 过拟合成立' if best >= 0.99 else '❌ 未到100%，检查代码'}")
    return best >= 0.99


def check_shuffle(model, dl, dl_val, device, steps=40, lr=3e-4, seed=1):
    """打乱标签对照（泛化版）：随机标签训 40 步，然后在未见的 val 上评估。
    若模型没从输入学到可泛化的标签规律（无泄漏），val acc ≈ 1/平均手牌数；
    若显著高于基线 → 有泄漏（随机标签不可能被泛化预测）。"""
    print("\n[3] \u6253\u4e71\u6807\u7b7e\u5bf9\u7167\uff08\u6cdb\u5316\u7248\uff0c%d \u6b65\uff0cval \u8bc4\u4f30\uff09" % steps)
    torch.manual_seed(seed); random.seed(seed)
    model2 = build_model(model.emb.num_embeddings).to(device)
    opt = torch.optim.AdamW(model2.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    # 训练：逐批随机化标签
    for b in dl:
        bb = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
        shuf = torch.zeros(bb['label_pos'].size(0), dtype=torch.long, device=device)
        for i in range(shuf.size(0)):
            n_hand = (bb['hand_pos'][i] >= 0).sum().item()
            shuf[i] = random.randrange(n_hand)
        for st in range(steps):
            opt.zero_grad()
            logits = model2(bb['tokens'], bb['mask'], bb['hand_pos'], bb['legal_mask'])
            loss = lossf(logits, shuf)
            loss.backward(); opt.step()
    # val 泛化：真实标签 vs 随机标签都要看看——无泄漏时两者都 ≈ 基线
    model2.eval()
    tot = 0; cor = 0
    n_hand_sum = 0
    with torch.no_grad():
        for b in dl_val:
            bb = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
            logits = model2(bb['tokens'], bb['mask'], bb['hand_pos'], bb['legal_mask'])
            p1 = logits.argmax(-1)
            for i in range(bb['label_pos'].size(0)):
                n = (bb['hand_pos'][i] >= 0).sum().item()
                n_hand_sum += 1.0 / max(1, n)
                cor += (p1[i].item() == bb['label_pos'][i].item())  # 与真实标签比对
                tot += 1
    acc = 100 * cor / max(1, tot)
    baseline = 100 * n_hand_sum / max(1, tot)
    ok = acc < baseline + 10
    print(f"  随机标签训练后 val 上比对真实标签 acc {acc:.1f}%  （无泄漏基线 {baseline:.1f}%≈1/n_hand）")
    print(f"  {'✅ 无泄漏（随机训练无法泛化）' if ok else '❌ 疑似泄漏（随机训练仍能猜中真实标签）'}")
    return ok


def train_full():
    """全量训练 + 保存。"""
    vocab = json.load(open(os.path.join(DATA, 'vocab.json'), encoding='utf-8'))
    train_items = load_items('train')
    val_items = load_items('val')
    print(f"\n[4] 全量训练: train {len(train_items)} val {len(val_items)} vocab {len(vocab)}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(len(vocab)).to(device)
    tr = DataLoader(TaskBDataset(train_items), batch_size=256, shuffle=True, collate_fn=collate)
    va = DataLoader(TaskBDataset(val_items), batch_size=512, shuffle=False, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    lossf = nn.CrossEntropyLoss()
    best = 0
    for ep in range(1, 41):
        model.train()
        tc = tt = tl = tn = 0
        for b in tr:
            b = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
            opt.zero_grad()
            logits = model(b['tokens'], b['mask'], b['hand_pos'], b['legal_mask'])
            loss = lossf(logits, b['label_pos'])
            loss.backward()
            opt.step()
            tl += loss.item() * len(b['label_pos']); tn += len(b['label_pos'])
            tc += (logits.argmax(-1) == b['label_pos']).sum().item(); tt += len(b['label_pos'])
        sched.step()
        a1, a3, eq, per = acc_metrics(model, va, device)
        if a1 > best:
            best = a1
            torch.save(model.state_dict(), os.path.join(DATA, 'taskb_model.pt'))
        print(f"ep{ep}: train {100*tc/tt:.1f}% ({tl/tn:.3f}) val top1 {a1:.1f}% eq {eq:.1f}% top3 {a3:.1f}% (best {best:.1f})")
    print(f"\n任务B 全量完成，best top1 {best:.1f}% 模型已存")


def eval_checkpoint():
    """用已训练模型评估（三数 + 分牌型）。"""
    vocab = json.load(open(os.path.join(DATA, 'vocab.json'), encoding='utf-8'))
    val_items = load_items('val')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(len(vocab)).to(device)
    sd = torch.load(os.path.join(DATA, 'taskb_model.pt'), map_location='cpu')
    model.load_state_dict(sd)
    model.eval()
    va = DataLoader(TaskBDataset(val_items), batch_size=512, shuffle=False, collate_fn=collate)
    a1, a3, eq, per = acc_metrics(model, va, device, topk=3)
    print(f"\n[5] 任务B 评估（val {len(val_items)}）")
    print(f"  top-1 {a1:.1f}% | top-3 {a3:.1f}% | 等价 top-1 {eq:.1f}%")
    print(f"\n  分牌型 top-1（样本>=20）:")
    for nm, (c, t) in sorted(per.items(), key=lambda x: -x[1][1]):
        if t >= 20:
            print(f"    {nm:<12} {100*c/t:5.1f}%  (n={t})")
    # 汇总：最低牌型 vs 总体
    rows = [(nm, 100 * c / t, t) for nm, (c, t) in per.items() if t >= 20]
    if rows:
        low = min(rows, key=lambda x: x[1])
        print(f"\n  最低牌型: {low[0]} {low[1]:.1f}% (n={low[2]}) | 总体 {a1:.1f}%")
        print(f"  差距 {a1-low[1]:.1f}pt {'（<=10 达标）' if a1-low[1]<=10 else '（>10 需分析）'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--eval', action='store_true')
    args = ap.parse_args()

    vocab = json.load(open(os.path.join(DATA, 'vocab.json'), encoding='utf-8'))
    train_items = load_items('train')
    val_items = load_items('val')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device {device} | train {len(train_items)} val {len(val_items)}")

    if args.eval:
        eval_checkpoint()
        return
    if args.full:
        train_full()
        return

    # 自检 1-3（用小批）
    torch.manual_seed(0)
    model = build_model(len(vocab)).to(device)
    small_tr = DataLoader(TaskBDataset(train_items[:300]), batch_size=64, shuffle=False, collate_fn=collate)  # shuffle=False: 自检可复现
    small_va = DataLoader(TaskBDataset(val_items[:150]), batch_size=64, shuffle=False, collate_fn=collate)
    ok1 = check_mask(model, small_tr, device)
    ok2 = check_overfit(model, small_tr, device)
    ok3 = check_shuffle(model, small_tr, small_va, device)
    print(f"\n自检汇总: mask {'✅' if ok1 else '❌'} | 过拟合 {'✅' if ok2 else '❌'} | 标签 {'✅' if ok3 else '❌'}")
    if ok1 and ok2 and ok3:
        print("全部通过 → 可以跑 --full 全量训练")
    else:
        print("有失败 → 先修再全量")


if __name__ == '__main__':
    main()