# -*- coding: utf-8 -*-
"""
src/train/model_taskc.py — 任务C 目标选择模型

复用 TaskBModel 结构：[SELF] 全局向量 → 对每个其他玩家（others 0/1）打分
→ masked softmax（非法目标 = -inf，概率 0）。最多 2 个其他玩家（斗地主）。
"""
import torch
import torch.nn as nn


class TaskCModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, layers=4, ff=1024,
                 dropout=0.1, pad_id=0, max_others=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.select_head = nn.Linear(d_model, max_others)

    def forward(self, tokens, mask, self_pos, legal_target=None):
        """tokens/mask/self_pos 与任务B 相同；legal_target: (B, max_others) 0/1。
        返回 logits (B, max_others) — 非法目标 -inf。"""
        x = self.emb(tokens)
        x = self.encoder(x, src_key_padding_mask=~mask)
        idx = self_pos.view(-1, 1, 1).expand(-1, 1, x.size(-1))
        h = x.gather(1, idx).squeeze(1)
        logits = self.select_head(self.norm(h))
        if legal_target is not None:
            logits = logits.masked_fill(legal_target == 0, -1e9)
        return logits