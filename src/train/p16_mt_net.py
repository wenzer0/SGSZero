# -*- coding: utf-8 -*-
"""P16 新动作空间网络与共享工具。

新 play 头 = 34 维：
  槽 0..11   = 牌型头（12 槽：候选牌 0..10 + 过槽 11）
  槽 12..33  = 目标位头（候选 k 的两个独立选中位：12+2k, 12+2k+1；
              位>0 → 选中该候选的第 1/第 2 个合法目标，可同时选 2 个
              → 一次出牌对 ≥2 个合法目标同时生效，即多目标出牌）
其余头（discard/resp/save/wuxie）与 FullBC 相同。
初始化：enc + discard/resp/save/wuxie 继承 P13εfix ep120 ckpt；
head_play 全新 xavier（维度改变无法继承，写死如实标注）。
参数量机械扩展报实际整数（<5e8）。
"""
import os
import torch
import torch.nn as nn
from p7_full_bc import FullBC, state60  # 复用 enc 结构与 state60

PLAY_DIM = 12          # 牌型头（候选 0..10 + 过 11）
TGT_DIM = 33           # 目标位（候选 k: 3k..3k+2 = 第1合法目标/第2合法目标/self）
PLAY_OUT = PLAY_DIM + TGT_DIM  # 45


class FullBCMT(FullBC):
    """play 头 34 维；其余头同 FullBC。"""

    def __init__(self, in_dim=60):
        super().__init__(in_dim)  # 会建 24 维 head_play，随后替换
        self.head_play = nn.Linear(128, PLAY_OUT)
        nn.init.xavier_uniform_(self.head_play.weight)
        nn.init.zeros_(self.head_play.bias)


def load_partial_mt(net, ckpt):
    """从 24 槽 ckpt 载入 enc + 4 个响应头；head_play 保持全新。
    返回载入的 key 名列表（如实标注）。"""
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    load_keys = []
    for k, v in list(sd.items()):
        if k.startswith('head_play'):
            continue   # 24 维旧头：维度改变，不继承
        if k in net.state_dict() and net.state_dict()[k].shape == v.shape:
            net.state_dict()[k].copy_(v)
            load_keys.append(k)
    return load_keys