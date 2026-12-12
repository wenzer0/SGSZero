"""
任务 A 的策略网络：输入状态 token 序列，判断「出牌阶段该不该出牌」。

结构（约 0.5M 参数）：
    Embedding(295 → 128)
      → 2 层 TransformerEncoder（4 头，ff 512）
      → 取 [SELF] 位置的向量
      → Linear(128 → 2)

为什么取 [SELF] 位置而不是 mean pool：
    [SELF] 在序列开头，经过两层 attention 后已经"看过"所有 token，天然是全局摘要。
    mean pool 会被手牌数量影响——手牌 8 张和 2 张的样本，平均出来的向量尺度不一样。
"""

import torch
import torch.nn as nn


class PolicyNet(nn.Module):
    """任务 A 网络：出/不出 二分类（决策头）+ 可选 手牌价值头（V7 LUPI）。

    价值头（value_head=True 时开启）：
      对每张手牌 CARD token 位置取编码器输出 → MLP → 13 类（v 分桶 0-12）。
      训练时提供 hand_pos/hand_v 监督；部署时不需要（模型只出决策）。

    兼容：不传 hand_pos 时，forward 只返回决策 logits（与 V6 相同），
          传了才返回 (logits, value_logits) —— V6 训练代码无需改动。
    """

    def __init__(self, vocab_size, d_model=128, nhead=4, layers=2, ff=512,
                 dropout=0.1, n_classes=2, pad_id=0, value_head=False,
                 v_nbins=13, state_value=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.value_head_enabled = value_head
        self.v_nbins = v_nbins
        self.state_value_enabled = state_value
        if value_head:
            self.value_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, v_nbins),
            )
        if state_value:
            # 局面价值头：[SELF] 全局向量 -> 标量 V(s)
            self.state_value_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1),
            )

    def forward(self, tokens, mask, self_pos, hand_pos=None):
        x = self.emb(tokens)
        # TransformerEncoder 要求 True = 被屏蔽，所以这里是 ~mask
        x = self.encoder(x, src_key_padding_mask=~mask)
        # 决策：取 [SELF] 位置
        idx = self_pos.view(-1, 1, 1).expand(-1, 1, x.size(-1))
        h = x.gather(1, idx).squeeze(1)
        logits = self.head(self.norm(h))

        if hand_pos is None:
            if self.state_value_enabled:
                sv = self.state_value_head(self.norm(h)).squeeze(-1)   # (B,)
                return logits, sv
            return logits  # V6 兼容

        # 价值头：对每张手牌 CARD token 位置取向量 → 分桶
        if not self.value_head_enabled:
            raise ValueError("模型未开启价值头（value_head=False），却传入了 hand_pos")
        # hand_pos: (B, max_hand)，-1 表示无牌 → 这些位置跳过
        B = x.size(0)
        valid = hand_pos >= 0
        pos = hand_pos.clamp(min=0)  # 越界安全
        idx2 = pos.unsqueeze(-1).expand(-1, -1, x.size(-1))
        hh = x.gather(1, idx2)                 # (B, max_hand, d_model)
        vlogits = self.value_head(self.norm(hh))  # (B, max_hand, 13)
        if self.state_value_enabled:
            sv = self.state_value_head(self.norm(h)).squeeze(-1)      # (B,)
            return logits, vlogits, valid, sv
        return logits, vlogits, valid
