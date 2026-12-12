# -*- coding: utf-8 -*-
"""P52x：槽0 目标位特征到底填了什么？与 label 是否同源？
① 维度与槽0 非零率 ② 用槽0 15 维手算 label 的匹配率 ③ 焦点牌是否真在槽0（对比 451 段）"""
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from p51_ab import collect_real, encode624, tgt_feats_r, feats_global_r
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

rows = collect_real(20261127, n_games=200)
X = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
print(f"N={len(y)}  维度={X.shape[1]}  y==0 比例={100*(y==0).mean():.1f}%")
print(f"全局特征维度 feats_global_r = {len(feats_global_r.__doc__ or '')} 字符 (仅参考)")
print(f"槽0 起点应为 451+8=459")

S0 = X[:, 459:474]
nonzero = (np.abs(S0).sum(1) > 0).sum()
print(f"\n① 槽0 15 维：非零行 = {nonzero}/{len(X)} ({100*nonzero/len(X):.1f}%)")
print(f"   槽0 前 4 行:\n{np.round(S0[:4], 2)}")

# ② 用槽0 15 维手算 label：位0 与 位1 的 (hp, seat) 比较
def label_from_slot0(s):
    if s[0] < 0.5: return None          # 位0 无合法目标
    hp0, seat0 = s[1], s[3]
    # 找位1 是否有合法
    if s[5] >= 0.5:
        hp1, seat1 = s[6], s[8]
        # min by (hp, seat)
        if (hp1, seat1) < (hp0, seat0): return 1.0
        return 0.0
    return 0.0

pred = np.array([label_from_slot0(s) if label_from_slot0(s) is not None else -1 for s in S0])
valid = pred >= 0
match = (pred[valid] == y[valid]).mean()
print(f"\n② 用槽0 15 维手算 min(hp,seat) 复现 label：")
print(f"   有效样本 {valid.sum()}/{len(y)}  匹配率 = {100*match:.2f}%")
print(f"   （若 <95% → 槽0 特征与 label 不同源；若 =100% → CV 69.1% 是优化/索引问题）")
