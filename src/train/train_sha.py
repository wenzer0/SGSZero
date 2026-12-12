# -*- coding: utf-8 -*-
"""
src/train/train_sha.py — 出杀子专家（时机判断模型）

独立小模型（复用 wuxie 管道），输入含显式时机特征（MYHP/SHA_USED/OPPHP/OPPHAND）。
标签: 1=出杀, 0=留杀（留杀=真人合法动作，作为负样本学习）。

自检:
  [1] 单批过拟合 100 步到 100%
  [2] 打乱标签对照（val 评估，随机训练不能泛化）
  [3] gid 无泄漏（build 已做，复查）
  [4] 基线: 全猜"留杀"=65%（数据分布）
用法:
  python src/train/train_sha.py            # 自检
  python src/train/train_sha.py --full     # 全量
  python src/train/train_sha.py --eval     # 评估（含分组曲线）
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

DATA = os.path.join(ROOT, 'data_sha')


class ShaDataset(Dataset):
    def __init__(self, items, max_len=192):
        self.items = items
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return {
            'tokens': torch.tensor(it['tokens'][:self.max_len], dtype=torch.long),
            'self_pos': torch.tensor(it['self_pos'], dtype=torch.long),
            'label': torch.tensor(it['label'], dtype=torch.long),
        }


def collate(batch, pad_id=0):
    maxlen = max(len(b["tokens"]) for b in batch)
    toks = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["tokens"])
        toks[i, :n] = b["tokens"]
        mask[i, :n] = True
    return {
        'tokens': toks, 'mask': mask,
        'self_pos': torch.stack([b["self_pos"] for b in batch]),
        'label': torch.stack([b["label"] for b in batch]),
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
    from src.train.train_wuxie import SmallWuxieNet
    return SmallWuxieNet(vocab_size)  # 128x2, ~0.34M, 2 类头


def eval_acc(model, dl, device):
    model.eval()
    tc = tt = 0
    with torch.no_grad():
        for b in dl:
            bb = {k: v.to(device) for k, v in b.items()}
            logits = model(bb['tokens'], bb['mask'], bb['self_pos'])
            tc += (logits.argmax(-1) == bb['label']).sum().item()
            tt += len(bb['label'])
    return 100 * tc / max(1, tt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--eval', action='store_true')
    args = ap.parse_args()

    train_items = load_items('train')
    val_items = load_items('val')
    vocab = json.load(open(os.path.join(DATA, 'vocab.json'), encoding='utf-8'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"sha子专家: train {len(train_items)} val {len(val_items)} vocab {len(vocab)} | {device}")

    tr_g = {it['gid'] for it in train_items}
    va_g = {it['gid'] for it in val_items}
    print(f"[0] gid 交集: {len(tr_g & va_g)} {'✅' if len(tr_g & va_g) == 0 else '❌'}")

    if args.eval:
        model = build_model(len(vocab)).to(device)
        model.load_state_dict(torch.load(os.path.join(DATA, 'sha_model.pt'), map_location='cpu'))
        vad = DataLoader(ShaDataset(val_items), batch_size=256, shuffle=False, collate_fn=collate)
        print(f"[eval] val acc: {eval_acc(model, vad, device):.1f}%")
        # 留杀召回（label=0 预测对）= 不误伤真人留杀
        model.eval()
        tp_hold = t_hold = 0
        with torch.no_grad():
            for b in vad:
                bb = {k: v.to(device) for k, v in b.items()}
                logits = model(bb['tokens'], bb['mask'], bb['self_pos'])
                for i in range(len(bb['label'])):
                    if bb['label'][i].item() == 0:
                        t_hold += 1
                        if logits.argmax(-1)[i].item() == 0:
                            tp_hold += 1
        print(f"留杀召回: {100*tp_hold/max(1,t_hold):.1f}% (不误伤真人留杀, 目标≥90%)")
        return

    if args.full:
        torch.manual_seed(7)
        model = build_model(len(vocab)).to(device)
        trd = DataLoader(ShaDataset(train_items), batch_size=256, shuffle=True, collate_fn=collate)
        vad = DataLoader(ShaDataset(val_items), batch_size=256, shuffle=False, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        lossf = nn.CrossEntropyLoss()
        best = 0
        for ep in range(1, 26):
            model.train()
            for b in trd:
                bb = {k: v.to(device) for k, v in b.items()}
                opt.zero_grad()
                logits = model(bb['tokens'], bb['mask'], bb['self_pos'])
                loss = lossf(logits, bb['label'])
                loss.backward()
                opt.step()
            vacc = eval_acc(model, vad, device)
            if vacc > best:
                best = vacc
                torch.save(model.state_dict(), os.path.join(DATA, 'sha_model.pt'))
            if ep % 5 == 0 or ep <= 2:
                print(f"  ep{ep}: val {vacc:.1f}% (best {best:.1f})")
        print(f"\n出杀子专家 全量完成 best {best:.1f}% 模型已存")
        return

    # ---- 自检 ----
    torch.manual_seed(7)
    model = build_model(len(vocab)).to(device)
    trd = DataLoader(ShaDataset(train_items[:256]), batch_size=64, shuffle=True, collate_fn=collate)
    vad = DataLoader(ShaDataset(val_items), batch_size=256, shuffle=False, collate_fn=collate)
    lossf = nn.CrossEntropyLoss()

    print("\n[1] 单批过拟合（100 步）")
    b = next(iter(trd))
    bb = {k: v.to(device) for k, v in b.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    best = 0
    for st in range(100):
        model.train()
        opt.zero_grad()
        loss = lossf(model(bb['tokens'], bb['mask'], bb['self_pos']), bb['label'])
        loss.backward()
        opt.step()
        acc = (model(bb['tokens'], bb['mask'], bb['self_pos']).argmax(-1) == bb['label']).float().mean().item()
        best = max(best, acc)
        if st % 20 == 0 or st == 99:
            print(f"  step {st:3d}: acc {acc*100:.0f}%")
    print(f"  best {best*100:.0f}% {'✅' if best >= 0.99 else '❌'}")

    print("\n[2] 打乱标签对照")
    torch.manual_seed(1); random.seed(1)
    model2 = build_model(len(vocab)).to(device)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=5e-4)
    shuf = bb['label'].clone()
    for i in range(len(shuf)):
        shuf[i] = random.randrange(2)
    for st in range(40):
        model2.train()
        opt2.zero_grad()
        loss = lossf(model2(bb['tokens'], bb['mask'], bb['self_pos']), shuf)
        loss.backward()
        opt2.step()
    model2.eval()
    with torch.no_grad():
        vb = next(iter(vad))
        vbb = {k: v.to(device) for k, v in vb.items()}
        acc2 = (model2(vbb['tokens'], vbb['mask'], vbb['self_pos']).argmax(-1) == vbb['label']).float().mean().item()
    print(f"  随机标签训练后 val: {acc2*100:.0f}% (基线~50-65%) {'✅' if acc2 < 0.7 else '❌ 疑泄漏'}")


if __name__ == '__main__':
    main()