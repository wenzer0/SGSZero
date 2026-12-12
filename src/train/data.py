"""
任务 A 的数据管道：判断「出牌阶段，出还是不出」。

只挑 kind == chooseToUse 的样本：
    标签 1 = 真的出牌了（ACT_USE）
    标签 0 = 没出（ACT_BOOL_F 表示放弃发动，ACT_PASS 表示取消）

为什么单独抽出来做二分类，而不是把 5 类一起做：
    kind 已经决定了动作类型，5 类分类有 72.8% 的免费基线，学不到东西。
    「出还是不出」才是三国杀真正的判断——手里有杀，什么时候该打、什么时候该忍。
"""

import json
import os

import torch
from torch.utils.data import Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# 允许用环境变量指定数据集目录（做新老 schema 对照实验用）
DATA = os.environ.get("NN_DATA") or os.path.join(ROOT, "data")

TASK_A_KIND = "chooseToUse"
ACT_USE = "ACT_USE"


def load_vocab():
    with open(os.path.join(DATA, "vocab.json"), encoding="utf-8") as f:
        return json.load(f)


def load_task_a(split, vocab):
    """split: 'train' | 'val'"""
    itos = {v: k for k, v in vocab.items()}
    use_id = vocab[ACT_USE]
    self_id = vocab["[SELF]"]

    path = os.path.join(DATA, "%s.jsonl" % split)
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("kind") != TASK_A_KIND:
                continue
            toks = r["tokens"]
            if self_id not in toks:
                continue
            label = 1 if r["action"][0] == use_id else 0

            # 手牌张数（分组评估用）：[HAND] 到下一个段标记之间，每张牌占 3 个 token
            n_hand = 0
            try:
                h0 = toks.index(vocab["[HAND]"])
                h1 = len(toks)
                for marker in ("[EQUIP]", "[JUDGE]", "[OTHER]", "[EOS]"):
                    mid = vocab[marker]
                    if mid in toks[h0 + 1:]:
                        h1 = min(h1, toks.index(mid, h0 + 1))
                n_hand = (h1 - h0 - 1) // 3
            except ValueError:
                n_hand = 0

            # V7 价值头监督：每张手牌 CARD token 位置 + v 分桶标签
            hand_pos = r.get("hand_pos") or []
            hand_v = r.get("hand_v") or []
            # 对齐：hand_pos/hand_v 与排序后手牌一一对应；越界/长度不符的直接截断
            if hand_pos and hand_v and len(hand_pos) == len(hand_v):
                hp = [p_ for p_ in hand_pos if 0 <= p_ < len(toks)]
                hv = [v_ for p_, v_ in zip(hand_pos, hand_v) if 0 <= p_ < len(toks)]
            else:
                hp, hv = [], []

            items.append({
                "tokens": toks,
                "label": label,
                "self_pos": toks.index(self_id),
                "gid": r.get("gid"),
                "n_hand": n_hand,
                "hand_pos": hp,
                "hand_v": hv,
                "state_value": r.get("state_value", 0.5),
            })
    return items


class TaskADataset(Dataset):
    def __init__(self, items, max_len=192):
        self.items = items
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        toks = it["tokens"][: self.max_len]
        return {
            "tokens": torch.tensor(toks, dtype=torch.long),
            "label": torch.tensor(it["label"], dtype=torch.long),
            "self_pos": torch.tensor(it["self_pos"], dtype=torch.long),
            "hand_pos": torch.tensor(it.get("hand_pos", []), dtype=torch.long),
            "hand_v": torch.tensor(it.get("hand_v", []), dtype=torch.long),
            "state_value": torch.tensor(it.get("state_value", 0.5), dtype=torch.float),
        }


def collate(batch, pad_id=0):
    maxlen = max(len(b["tokens"]) for b in batch)
    toks = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["tokens"])
        toks[i, :n] = b["tokens"]
        mask[i, :n] = True
    # 价值头：手牌位置 + v 标签，按最大手牌数 padding（mask 指示有效位置）
    max_hand = max((len(b["hand_pos"]) for b in batch), default=0)
    hp = torch.full((len(batch), max_hand), -1, dtype=torch.long)   # -1 = 无牌
    hv = torch.full((len(batch), max_hand), -1, dtype=torch.long)   # -1 = 无标签
    hpm = torch.zeros((len(batch), max_hand), dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["hand_pos"])
        if n:
            hp[i, :n] = b["hand_pos"]
            hv[i, :n] = b["hand_v"]
            hpm[i, :n] = True
    return {
        "tokens": toks,
        "mask": mask,
        "self_pos": torch.stack([b["self_pos"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "hand_pos": hp,
        "hand_v": hv,
        "hand_mask": hpm,
        "state_value": torch.tensor([b.get("state_value", 0.5) for b in batch],
                                    dtype=torch.float),
    }
