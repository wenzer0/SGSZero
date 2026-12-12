# -*- coding: utf-8 -*-
"""P58 件0 补测校正：样本口径对齐执行令 N=15567（样本数，非对局数）。"""
import sys, time, random
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src', 'train'))
sys.path.insert(0, _ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from p54b_repro import Net624, build_train, train_student
import torch

N_SMP = 15567
Xb, Ycb, Jb = build_train(20261127, n=4000)   # 产出 > 15567 样本即截断
Xb, Ycb, Jb = Xb[:N_SMP], Ycb[:N_SMP], Jb[:N_SMP]
print(f"[件0 校正] 样本={len(Jb)} 槽0合法={100*(Xb[:,459]==1).mean():.1f}%",
      flush=True)
for ts in (20261127, 20281127, 20291227):
    net, jacc, j1r, j1o = train_student(Xb, Ycb, Jb, ts, steps=3000)
    print(f"[件0 校正 ts{ts}] j_acc={100*jacc:.2f}% "
          f"位1召回={100*j1r:.2f}% 位1输出(len>=2)={100*j1o:.2f}%",
          flush=True)