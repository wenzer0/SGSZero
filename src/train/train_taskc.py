# -*- coding: utf-8 -*-
"""
src/train/train_taskc.py — 任务C 训练 + 自检（沿用任务B 纪律）

自检:
  [1] mask 正确性: 非法目标位置概率必须为 0
  [2] 单批过拟合: 100 步等价到 ~100%
  [3] 打乱标签对照: val 评估（随机训练不能泛化）
  [4] gid 无泄漏（build 时已切，这里再查）
用法:
  python src/train/train_taskc.py              # 自检
  python src/train/train_taskc.py --full       # 全量
  python src/train/train_taskc.py --eval       # 评估
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA = os.path.join(ROOT, 'data_v10_taskc')
MAX_OTHERS = 2


class TaskCDataset(Dataset):
    def __init__(self, items, max_len=192):
        self.items = items
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        lm = torch.zeros(MAX_OTHERS, dtype=torch.long)
        lm[:len(it['legal_target_mask'])] = torch.tensor(it['legal_target_mask'])
        return {
            'tokens': torch.tensor(it['tokens'][:self.max_len], dtype=torch.long),
            'self_pos': torch.tensor(it['self_pos'], dtype=torch.long),
            'legal_target': lm,
            'label_pos': torch.tensor(it['label_pos'], dtype=torch.long),
        }


def collate(batch, pad_id=0, max_others=MAX_OTHERS):
    maxlen = max(len(b["tokens"]) for b in batch)
    toks = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["tokens"])
        toks[i, :n] = b["tokens"]
        mask[i, :n] = True
    lt = torch.stack([b["legal_target"] for b in batch])
    return {
        'tokens': toks, 'mask': mask,
        'self_pos': torch.stack([b["self_pos"] for b in batch]),
        'legal_target': lt,
        'label_pos': torch.stack([b["label_pos"] for b in batch]),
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


def build_model(vocab_size):
    from src.train.model_taskc import TaskCModel
    return TaskCModel(vocab_size)


def eval_acc(model, dl, device):
    model.eval()
    tc = tt = 0
    with torch.no_grad():
        for b in dl:
            bb = {k: v.to(device) for k, v in b.items()}
            logits = model(bb['tokens'], bb['mask'], bb['self_pos'], bb['legal_target'])
            tc += (logits.argmax(-1) == bb['label_pos']).sum().item()
            tt += len(bb['label_pos'])
    return 100 * tc / max(1, tt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--eval', action='store_true')
    args = ap.parse_args()

    import json as _json
    vocab = _json.load(open(os.path.join(DATA, 'vocab.json'), encoding='utf-8'))
    train_items = load_items('train')
    val_items = load_items('val')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"taskC: train {len(train_items)} val {len(val_items)} | {device}")

    # gid 无泄漏
    tr_g = {it['gid'] for it in train_items}
    va_g = {it['gid'] for it in val_items}
    print(f"[0] gid 交集: {len(tr_g & va_g)} {'✅' if len(tr_g & va_g) == 0 else '❌ 泄漏'}")

    if args.eval:
        model = build_model(len(vocab)).to(device)
        model.load_state_dict(torch.load(os.path.join(DATA, 'taskc_model.pt'),
                                         map_location='cpu'))
        vad = DataLoader(TaskCDataset(val_items), batch_size=256, shuffle=False, collate_fn=collate)
        print(f"[eval] val top-1: {eval_acc(model, vad, device):.1f}%")
        return
    if args.full:
        torch.manual_seed(7)
        model = build_model(len(vocab)).to(device)
        trd = DataLoader(TaskCDataset(train_items), batch_size=256, shuffle=True, collate_fn=collate)
        vad = DataLoader(TaskCDataset(val_items), batch_size=256, shuffle=False, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        lossf = nn.CrossEntropyLoss()
        best = 0
        for ep in range(1, 41):
            model.train()
            for b in trd:
                bb = {k: v.to(device) for k, v in b.items()}
                opt.zero_grad()
                logits = model(bb['tokens'], bb['mask'], bb['self_pos'], bb['legal_target'])
                loss = lossf(logits, bb['label_pos'])
                loss.backward()
                opt.step()
            vacc = eval_acc(model, vad, device)
            if vacc > best:
                best = vacc
                torch.save(model.state_dict(), os.path.join(DATA, 'taskc_model.pt'))
            if ep % 5 == 0 or ep <= 2:
                print(f"ep{ep}: val {vacc:.1f}% (best {best:.1f})")
        print(f"\n任务C 全量完成 best {best:.1f}% 模型已存")
        return

    # ---- 自检 ----
    torch.manual_seed(7)
    model = build_model(len(vocab)).to(device)

    # [1] mask 正确性
    print("\n[1] mask 自检：非法目标位置概率应为 0")
    small = DataLoader(TaskCDataset(train_items[:64]), batch_size=16, shuffle=False, collate_fn=collate)
    b = next(iter(small))
    bb = {k: v.to(device) for k, v in b.items()}
    model.eval()
    with torch.no_grad():
        # 真实场景：取一个合法目标恰为1个的样本（另一个 = 非法）
        lt = bb['legal_target'].clone()
        singles = (lt.sum(1) == 1).nonzero().flatten()
        if len(singles) == 0:
            lt0 = lt.clone(); lt0[0, 0] = 1; lt0[0, 1] = 0  # 人为制造单合法
            i = 0
        else:
            i = singles[0].item()
        illegal_idx = (lt[i] == 0).nonzero().flatten()  # 非法位置
        logits = model(bb['tokens'], bb['mask'], bb['self_pos'], lt)
        probs = logits.softmax(-1)
        bad = probs[i][illegal_idx].max().item()
        print(f"  单合法目标样本: 非法位置概率 max={bad:.6f}  {'✅ =0' if bad < 1e-6 else '❌ 非0'}")

    # [2] 单批过拟合
    print("\n[2] 单批过拟合（100 步）")
    small64 = DataLoader(TaskCDataset(train_items[:64]), batch_size=64, shuffle=False, collate_fn=collate)
    b2 = next(iter(small64))
    bb2 = {k: v.to(device) for k, v in b2.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    lossf = nn.CrossEntropyLoss()
    best = 0
    for st in range(100):
        model.train()
        opt.zero_grad()
        logits = model(bb2['tokens'], bb2['mask'], bb2['self_pos'], bb2['legal_target'])
        loss = lossf(logits, bb2['label_pos'])
        loss.backward()
        opt.step()
        acc = (logits.argmax(-1) == bb2['label_pos']).float().mean().item()
        best = max(best, acc)
        if st % 20 == 0 or st == 99:
            print(f"  step {st:3d} acc {acc*100:.0f}%")
    print(f"  best {best*100:.0f}% {'✅' if best >= 0.99 else '❌'}")

    # [3] 打乱标签
    print("\n[3] 打乱标签对照（泛化版）")
    torch.manual_seed(1); random.seed(1)
    model2 = build_model(len(vocab)).to(device)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=3e-4)
    shuf = bb2['label_pos'].clone()
    for i in range(len(shuf)):
        n_legal = bb2['legal_target'][i].sum().item()
        if n_legal >= 2:
            shuf[i] = random.randrange(n_legal)
    for st in range(40):
        model2.train()
        opt2.zero_grad()
        logits = model2(bb2['tokens'], bb2['mask'], bb2['self_pos'], bb2['legal_target'])
        loss = lossf(logits, shuf)
        loss.backward()
        opt2.step()
    # val 泛化
    vad = DataLoader(TaskCDataset(val_items[:100]), batch_size=100, shuffle=False, collate_fn=collate)
    vb = next(iter(vad))
    vbb = {k: v.to(device) for k, v in vb.items()}
    model2.eval()
    with torch.no_grad():
        acc2 = (model2(vbb['tokens'], vbb['mask'], vbb['self_pos'], vbb['legal_target'])
                .argmax(-1) == vbb['label_pos']).float().mean().item()
    print(f"  随机标签训练后 val: {acc2*100:.0f}% （基线≈50%） "
          f"{'✅ 无法泛化' if acc2 < 0.6 else '❌ 疑泄漏'}")


if __name__ == '__main__':
    main()