# -*- coding: utf-8 -*-
"""P61x：seen_h 的 return og(game,p) 是否改变了被测策略？
① 统计状态回访次数（被 RuleAI 接管的决策点）
② 若回访比率高，则整局轨迹与未去重版本完全不同"""
import os, sys, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student
from p61_layers import eval_layers, SEED_SC
import inspect

src = inspect.getsource(eval_layers)
print("=== eval_layers 里 seen_h 的处理 ===")
for i, l in enumerate(src.split('\n')):
    if 'seen_h' in l or 'return og' in l:
        print(f"  {l.strip()}")

X,Yc,J = build_train(SEED_SC, n=1200); X,Yc,J = X[:4000],Yc[:4000],J[:4000]
net, jacc, *_ = train_student(X,Yc,J,SEED_SC,steps=1500)
print(f"\nj_acc={100*jacc:.1f}%")

# 统计：不去重时一局有多少决策点 vs 去重后
w, layers = eval_layers(SEED_SC, net, 'A', n=60)
print(f"\n=== 决策点计数（去重后）===")
c = collections.Counter()
for g in layers:
    for h, s, k in g:
        c[k] += 1
print(f"  {dict(c)}  总 {sum(c.values())}")
print(f"  平均每局 {sum(c.values())/len(layers):.1f} 个决策点")
