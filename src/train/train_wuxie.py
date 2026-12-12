# -*- coding: utf-8 -*-
"""定型独立无懈小模型：训 20 epoch、存 wuxie_model.pt + metrics。"""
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


class SmallWuxieNet(nn.Module):
    def __init__(self, vocab_size, d_model=128, layers=2, nhead=4, ff=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=ff, batch_first=True,
                                         norm_first=True, dropout=0.15)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, tokens, mask, self_pos):
        x = self.emb(tokens)
        x = self.encoder(x, src_key_padding_mask=~mask)
        idx = self_pos.view(-1, 1, 1).expand(-1, 1, x.size(-1))
        h = x.gather(1, idx).squeeze(1)
        return self.head(self.norm(h))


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
        items.append({'tokens': ids, 'label': lab,
                      'self_pos': ids.index(self_id), 'gid': r.get('gid')})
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
    print(f"wuxie: train {len(tr)} | val {len(va)}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = SmallWuxieNet(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数 {n_params/1e6:.2f}M")

    trd = DataLoader(WuxieDataset(tr), batch_size=64, shuffle=True, collate_fn=collate)
    vad = DataLoader(WuxieDataset(va), batch_size=256, shuffle=False, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    lossf = nn.CrossEntropyLoss()

    best = 0.0
    best_state = None
    for ep in range(1, 21):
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
        if vacc > best:
            best = vacc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep <= 2:
            print(f"ep{ep}: val {vacc:.1f}% (best {best:.1f})")
    print(f"\n定型 best val {best:.1f}%")
    torch.save(best_state, os.path.join(ROOT, 'data_v10', 'wuxie_model.pt'))
    json.dump({'best_acc': best, 'params': n_params},
              open(os.path.join(ROOT, 'data_v10', 'wuxie_metrics.json'), 'w'))
    print("SAVED data_v10/wuxie_model.pt")


if __name__ == '__main__':
    main()