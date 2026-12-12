# -*- coding: utf-8 -*-
"""
src/train/model_taskb.py — 任务B 选牌模型（手牌内选择 + masked softmax）

独立模型（不与任务A 合网）：
  encoder(共享结构 512x4 可选) -> 对 hand_pos 位置取向量 -> 每手牌 logit
  -> masked softmax：非法位置(legal_mask=0 或 无牌) logit=-inf，概率=0

forward 返回 (logits, labels_valid?) —— 训练用 CE on label_pos；评估用 argmax。

关键：mask 正确性自检（用户要求）——人为把某张牌 legal_mask 设 0，
对应位置概率必须为 0（softmax 后），否则 mask 写错。
"""
import torch
import torch.nn as nn


class TaskBModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, layers=4, ff=1024,
                 dropout=0.1, pad_id=0, max_hand=24):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.select_head = nn.Linear(d_model, 1)   # 每手牌向量 -> logit
        self.max_hand = max_hand

    def forward(self, tokens, mask, hand_pos, legal_mask=None):
        """
        tokens: (B, L)   mask: (B, L) True=有效（注意 collate 语义）
        hand_pos: (B, max_hand) 每手牌 CARD token 位置；-1=无牌；与排序后手牌对齐
        legal_mask: (B, max_hand) 0/1；1=该位置可合法打出；None=全部合法
        return: logits (B, max_hand) —— 已被 -inf mask，softmax 即选牌概率
        """
        B = tokens.size(0)
        x = self.emb(tokens)
        x = self.encoder(x, src_key_padding_mask=~mask)  # collate: True=有效 -> 转 False=不屏蔽
        # 取每张手牌位置向量
        valid = hand_pos >= 0                       # (B, max_hand)
        pos = hand_pos.clamp(min=0)
        idx = pos.unsqueeze(-1).expand(-1, -1, x.size(-1))
        hh = x.gather(1, idx)                       # (B, max_hand, d)
        logits = self.select_head(self.norm(hh)).squeeze(-1)   # (B, max_hand)
        # mask：无牌位置 -inf
        logits = logits.masked_fill(~valid, -1e9)
        # mask：非法位置 -inf（用户要求：非法 logit 置 -inf）
        if legal_mask is not None:
            logits = logits.masked_fill(legal_mask == 0, -1e9)
        return logits

    def predict(self, tokens, mask, hand_pos, legal_mask=None):
        """返回 (top1_idx, probs)。probs 含 -inf 位置的 0。"""
        with torch.no_grad():
            logits = self.forward(tokens, mask, hand_pos, legal_mask)
            probs = logits.softmax(-1)
            top1 = logits.argmax(-1)
        return top1, probs