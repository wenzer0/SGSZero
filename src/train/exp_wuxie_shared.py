# -*- coding: utf-8 -*-
"""无懈任务 A/B 实验：共享V13冻结骨干 vs 独立小模型。

用同一份 data 集（source_wuxie.jsonl, gid 切分），对比两种架构的 val 精度：
  方案1（共享）：加载 V13 任务A 权重，冻结 encoder，只训新「无懈头」（替换原 head）
  方案2（独立）：128×2 小模型从头训

只跑方案1（共享），单独脚本。结论后跑方案2。
"""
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


class WuxieDataset(Dataset):
    def __init__(self, items, max_len=192):
        self.items = items
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return {
            'tokens': torch.tensor(it['tokens'][:self.max_len], dtype=torch.long),
            'label': torch.tensor(it['label'], dtype=torch.long),
            'self_pos': torch.tensor(it['self_pos'], dtype=torch.long),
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


def build_items(vocab):
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    from src.tok.tokenizer import Tokenizer
    tok = Tokenizer(vocab)

    rows = []
    with open(os.path.join(ROOT, 'data_v10', 'source_wuxie.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            res = r.get('result') or {}
            cards = res.get('cards') or []
            played = any('wuxie' in str(c) for c in cards)
            rows.append((r, 1 if played else 0))

    gids = sorted({r.get('gid') for r, _ in rows})
    rng = random.Random(7)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * 0.1))
    val_gids = set(gids[:n_val])

    items = []
    for r, lab in rows:
        ids, _, _ = tok.encode_state_detailed(r)
        self_id = vocab['[SELF]']
        if self_id not in ids:
            continue
        items.append({
            'tokens': ids, 'label': lab,
            'self_pos': ids.index(self_id),
            'gid': r.get('gid'),
        })
    tr = [it for it in items if it['gid'] not in val_gids]
    va = [it for it in items if it['gid'] in val_gids]
    return tr, va


def main():
    torch.manual_seed(7)
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab = D.load_vocab()

    tr, va = build_items(vocab)
    print(f"wuxie: train {len(tr)} (打{sum(1 for it in tr if it['label'])}) | val {len(va)}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 共享方案：加载 V13 任务A（当前 taskA_model.pt），冻结 encoder，换 head 为 2 类
    from src.train.model import PolicyNet
    model = PolicyNet(len(vocab), d_model=512, layers=4, value_head=False,
                      state_value=False, n_classes=2)
    sd = torch.load(os.path.join(ROOT, 'data_v10', 'taskA_model.pt'), map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    model.load_state_dict(sd, strict=False)   # head 不同（2 类），只预训练 encoder
    # 冻结 encoder（保持任务A学到的局面理解）
    for p in model.emb.parameters():
        p.requires_grad = False
    for p in model.encoder.parameters():
        p.requires_grad = False
    for p in model.norm.parameters():
        p.requires_grad = False
    # 只有 head 可训（新的无懈头）
    for p in model.head.parameters():
        p.requires_grad = True
    model.to(device)

    trd = DataLoader(WuxieDataset(tr), batch_size=64, shuffle=True, collate_fn=collate)
    vad = DataLoader(WuxieDataset(va), batch_size=256, shuffle=False, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    lossf = nn.CrossEntropyLoss()

    best = 0
    for ep in range(1, 16):
        model.train()
        for b in trd:
            bb = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            logits = model(bb['tokens'], bb['mask'], bb['self_pos'])
            loss = lossf(logits, bb['label'])
            loss.backward()
            opt.step()
        model.eval()
        vc = vt = 0
        with torch.no_grad():
            for b in vad:
                bb = {k: v.to(device) for k, v in b.items()}
                logits = model(bb['tokens'], bb['mask'], bb['self_pos'])
                vc += (logits.argmax(-1) == bb['label']).sum().item()
                vt += len(bb['label'])
        vacc = 100 * vc / vt
        best = max(best, vacc)
        print(f"  shared ep{ep}: val {vacc:.1f}% (best {best:.1f})")
    # 基线：全猜多数(不出) = 不打率
    base = 100 * sum(1 for it in va if it['label'] == 0) / len(va)
    print(f"\n共享方案（冻结V13骨干+新无懈头）best: {best:.1f}% | 基线(全猜不打) {base:.1f}%")


if __name__ == '__main__':
    main()