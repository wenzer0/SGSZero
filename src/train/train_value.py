# -*- coding: utf-8 -*-
"""训 V(s) 价值头（阶段1 核心）—— 复用 V13 encoder + 新 value head。

数据: data_z/z_landlord.jsonl + z_farmer.jsonl（(state, z)，z=记录者视角胜+1/负-1）
架构: V13 的 emb+encoder（预训练初始化）→ state_value_head（新训，MSE→z）
tokenizer: tokenizer_v13（与 V13 训练编码一致）
评估（用户三指标 + 分桶）:
  [1] V(s) 预测分布展宽（不挤死 −0.4）
  [2] V(s) 与 z 相关性 > 0.3
  [3] 不同局面 V(s) 方差明显
  分桶: 正常局(牌堆>20) vs 长局(160+桶, 牌堆≤20) 相关对比
  按用户决定1：若学成常数 → 分身份训练/正样本加权（现在不动）

用法: python src/train/train_value.py --epochs 12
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


class ValueDataset(Dataset):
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
            'z': torch.tensor(it['z'], dtype=torch.float),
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
        'z': torch.stack([b["z"] for b in batch]),
    }


def load_items():
    from src.tok.tokenizer_v13 import Tokenizer
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab = D.load_vocab()
    tok = Tokenizer(vocab)

    def _load_one(path, tok, vocab):
        out = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                ids, _, _ = tok.encode_state_detailed({'state': r['state']})
                if vocab['[SELF]'] not in ids:
                    continue
                out.append({
                    'tokens': ids, 'self_pos': ids.index(vocab['[SELF]']),
                    'z': r['z'], 'deck': r['state'].get('deck', 0),
                    'gid': r['state'].get('gid'),
                })
        return out

    sp = os.path.join(ROOT, 'data_z', 'soft_train.jsonl')
    sv = os.path.join(ROOT, 'data_z', 'soft_val.jsonl')
    if os.path.exists(sp) and os.path.exists(sv):
        tr = _load_one(sp, tok, vocab)
        va = _load_one(sv, tok, vocab)
        print(f"软标签模式: soft_train {len(tr)} / soft_val {len(va)}")
        return tr, va
    items = []
    for split in ('z_landlord', 'z_farmer'):
        items.extend(_load_one(os.path.join(ROOT, 'data_z', f'{split}.jsonl'), tok, vocab))
    random.Random(7).shuffle(items)
    n_val = max(1, int(len(items) * 0.1))
    return items[n_val:], items[:n_val]


class ValueNet(nn.Module):
    """V13 encoder + 新 value head（MSE→z）。"""

    def __init__(self, vocab_size, d_model=512, layers=4, nhead=8, ff=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=ff, batch_first=True,
                                         norm_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, tokens, mask, self_pos):
        x = self.emb(tokens)
        x = self.encoder(x, src_key_padding_mask=~mask)
        idx = self_pos.view(-1, 1, 1).expand(-1, 1, x.size(-1))
        h = x.gather(1, idx).squeeze(1)
        return self.value_head(self.norm(h)).squeeze(-1)  # (B,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--bs', type=int, default=256)
    args = ap.parse_args()

    tr, va = load_items()
    print(f"V(s) 训练数据: train {len(tr)} / val {len(va)}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab = D.load_vocab()

    model = ValueNet(len(vocab)).to(device)
    # 迁移：V13 encoder 预训练初始化
    sd = torch.load(os.path.join(ROOT, 'data_v10', 'taskA_model.pt'), map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    own = model.state_dict()
    for k in ('emb.weight', 'norm.weight', 'norm.bias'):
        if k in sd:
            own[k] = sd[k]
    for k in sd:
        if k.startswith('encoder.') and k in own:
            own[k] = sd[k]
    model.load_state_dict(own)
    print("已用 V13 encoder 预训练初始化（emb/norm/encoder）")

    trd = DataLoader(ValueDataset(tr), batch_size=args.bs, shuffle=True, collate_fn=collate)
    vad = DataLoader(ValueDataset(va), batch_size=512, shuffle=False, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters()], lr=args.lr, weight_decay=0.01)
    lossf = nn.MSELoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = n = 0
        for b in trd:
            bb = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            pred = model(bb['tokens'], bb['mask'], bb['self_pos'])
            loss = lossf(pred, bb['z'])
            loss.backward()
            opt.step()
            tot += loss.item() * len(bb['z'])
            n += len(bb['z'])
        # val MSE
        model.eval()
        vm = vn = 0
        preds_all = []
        zs_all = []
        with torch.no_grad():
            for b in vad:
                bb = {k: v.to(device) for k, v in b.items()}
                p = model(bb['tokens'], bb['mask'], bb['self_pos'])
                vm += ((p - bb['z']) ** 2).sum().item()
                vn += len(bb['z'])
                preds_all.extend(p.cpu().tolist())
                zs_all.extend(bb['z'].cpu().tolist())
        if ep % 3 == 0 or ep <= 2:
            print(f"ep{ep}: trainMSE {tot/n:.4f} | valMSE {vm/vn:.4f}")

    # ---- 用户三指标 ----
    import statistics
    preds = preds_all
    zs = zs_all
    print("\n===== V(s) 三指标（用户决定1）=====")
    print(f"[1] 预测分布: min {min(preds):.3f} max {max(preds):.3f} "
          f"mean {statistics.mean(preds):.3f} std {statistics.stdev(preds):.3f}")
    print(f"    分布样例: {[round(x,2) for x in sorted(preds)[::max(1,len(preds)//10)]]}")
    # 相关性
    n_ = len(preds)
    mp, mz = statistics.mean(preds), statistics.mean(zs)
    sp = statistics.stdev(preds); sz = statistics.stdev(zs)
    corr = sum((a-mp)*(b-mz) for a, b in zip(preds, zs)) / max(1e-9, (n_-1)*sp*sz)
    print(f"[2] V(s) 与 z 相关性: {corr:.3f} {'✅ >0.3' if corr>0.3 else '⚠️ <=0.3'}")
    print(f"[3] 方差: {sp**2:.4f} (std {sp:.3f}) {'✅ 明显' if sp>0.1 else '⚠️ 近0=常数'}")

    # 直方图验收（用户标准：中间值有样本 = 连续分布）
    hist = collections.Counter()
    for p in preds:
        b = '[-1,-0.7)' if p < -0.7 else ('[-0.7,-0.3)' if p < -0.3
             else ('[-0.3,0.3)' if p < 0.3 else ('[0.3,0.7)' if p < 0.7 else '[0.7,1]')))
        hist[b] += 1
    line = '  '.join(f'{k}:{hist.get(k,0)}' for k in
                     ['[-1,-0.7)', '[-0.7,-0.3)', '[-0.3,0.3)', '[0.3,0.7)', '[0.7,1]'])
    mid = hist.get('[-0.3,0.3)', 0)
    print(f"[直方图] {line}")
    print(f"  中间值(-0.3~0.3)占比: {100*mid/max(1,len(preds)):.1f}% "
          f"{'✅ 连续分布' if mid/max(1,len(preds)) > 0.05 else '⚠️ 仍两端'}")
    torch.save(model.state_dict(), os.path.join(ROOT, 'data_z', 'value_model.pt'))
    print("\nSAVED data_z/value_model.pt")


if __name__ == '__main__':
    main()