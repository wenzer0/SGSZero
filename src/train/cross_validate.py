# -*- coding: utf-8 -*-
"""
交叉验证：用旧混合验证集（43局/2390条 chooseToUse）测 v5 新模型。

关键点：
- v5 模型用 data_v5 词表（token id 与 data/ 不同），不能直接吃 data/val.jsonl
- 所以从 bot/dataset.jsonl 抽旧验证集的 gid（43 局），用 data_v5 的 Tokenizer 重新编码，
  再加载 data_v5/taskA_model.pt 推理
- label 逻辑与 data.py 一致：action[0] == ACT_USE → 1（出牌），否则 0（不出）

用法：
    NN_DATA=data_v5 .venv/Scripts/python.exe src/train/cross_validate.py
    设 --model 可指定别的模型文件（默认 data_v5/taskA_model.pt）
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tok"))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data import TaskADataset, collate, load_vocab
from model import PolicyNet
from tokenizer import Tokenizer

ROOT = os.getcwd()
DATA = os.environ.get("NN_DATA") or os.path.join(ROOT, "data")


def old_val_gids():
    """旧混合验证集的 gid 集合（data/val.jsonl，43 局）。"""
    gids = set()
    with open(os.path.join(ROOT, "data", "val.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gids.add(json.loads(line)["gid"])
    return gids


def encode_with_v5(gids, tok):
    """从 bot/dataset.jsonl 抽这些 gid 的 chooseToUse 记录，用 v5 词表编码。"""
    items = []
    use_id = tok.vocab["ACT_USE"]
    self_id = tok.vocab["[SELF]"]
    with open(os.path.join(ROOT, "bot", "dataset.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("gid") not in gids:
                continue
            if r.get("kind") != "chooseToUse":
                continue
            st = r.get("state") or {}
            if not st.get("name") or st.get("hp") is None:
                continue
            if not r.get("result"):
                continue
            toks = tok.encode_state(r)
            if self_id not in toks:
                continue
            act = tok.encode_action(r)
            if not act:
                continue
            label = 1 if act[0] == use_id else 0
            # 手牌张数（与 data.py 一致）
            n_hand = 0
            try:
                h0 = toks.index(tok.vocab["[HAND]"])
                h1 = len(toks)
                for marker in ("[EQUIP]", "[JUDGE]", "[OTHER]", "[EOS]"):
                    mid = tok.vocab[marker]
                    if mid in toks[h0 + 1:]:
                        h1 = min(h1, toks.index(mid, h0 + 1))
                n_hand = (h1 - h0 - 1) // 3
            except ValueError:
                n_hand = 0
            items.append({
                "tokens": toks, "label": label,
                "self_pos": toks.index(self_id),
                "gid": r["gid"], "n_hand": n_hand,
            })
    return items


def confusion(pred, gold, n=2):
    m = [[0] * n for _ in range(n)]
    for p, g in zip(pred, gold):
        m[g][p] += 1
    return m


def prf(cm, n=2):
    out = []
    for i in range(n):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"precision": p, "recall": r, "f1": f, "support": sum(cm[i])})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(DATA, "taskA_model.pt"))
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}\n")

    gids = old_val_gids()
    print(f"旧验证集 gid（43局）: {len(gids)}")

    vocab = load_vocab()  # 从 DATA(=data_v5) 读词表
    tok = Tokenizer(vocab)
    items = encode_with_v5(gids, tok)
    print(f"用 v5 词表重编码旧验证集 → 任务A {len(items)} 条")

    model = PolicyNet(len(vocab), d_model=args.d_model, layers=args.layers,
                      dropout=args.dropout).to(device)
    sd = torch.load(args.model, map_location=device)
    model.load_state_dict(sd)
    model.eval()

    ds = TaskADataset(items)
    dl = DataLoader(ds, batch_size=512, shuffle=False, collate_fn=collate)
    preds, golds = [], []
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            logits = model(b["tokens"], b["mask"], b["self_pos"])
            preds += logits.argmax(-1).cpu().tolist()
            golds += b["label"].cpu().tolist()

    cm = confusion(preds, golds)
    acc = sum(cm[i][i] for i in range(2)) / max(1, len(golds))
    mf1 = sum(x["f1"] for x in prf(cm)) / 2
    per = prf(cm)

    print("\n=== 交叉验证结果（旧2390验证集, 跑v5模型）===")
    print(f"模型: {args.model}")
    print(f"验证样本: {len(golds)}  | 基线(全猜多数类): {max(sum(golds), len(golds)-sum(golds))/max(1,len(golds))*100:.1f}%")
    print(f"准确率: {acc*100:.1f}%  |  macro-F1: {mf1:.3f}")
    print("\n混淆矩阵（行=真实, 列=预测）:")
    print(f"  真实不出: {cm[0]}")
    print(f"  真实出牌: {cm[1]}")
    print("\n每类:")
    for name, x in zip(["不出", "出牌"], per):
        print(f"  {name}: prec {x['precision']:.3f}  recall {x['recall']:.3f}  f1 {x['f1']:.3f}  n={x['support']}")

    # 对比：旧混合模型在该验证集的参考值（78.7%）在报告里有
    print("\n参考：旧混合模型(78.7%)是它自己的验证集(2390条同源)上的数字")


if __name__ == "__main__":
    main()