# -*- coding: utf-8 -*-
import os, sys, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn.functional as F
from p53b_distill import Net624

# 直接合成小批：不 import p53x_fix（它的 build 在 import 时不跑，但 train 需要 X）
rng = np.random.RandomState(0)
X = rng.randn(256, 624).astype(np.float32)
Y = np.zeros((256, 45), dtype=np.float32)
Y[:, :12] = -1e9
for i in range(256):
    ci = i % 12
    Y[i, :12] = -1e9; Y[i, ci] = 1.0
    Y[i, 12:15] = 0.0
    Y[i, 12 + (i % 2)] = 1.0     # 位0/位1 各半

net = Net624()
Xt = torch.from_numpy(X); Yt = torch.from_numpy(Y)
q = net(Xt)
v = Yt[:, :12] > -1e8
lc = F.cross_entropy(q[:, :12]*v.float(), Yt[:, :12].argmax(1))
lm = F.mse_loss(q[:, 12:45], Yt[:, 12:45])
print(f"初始 loss_card (12类 CE) = {lc.item():.4f}")
print(f"初始 loss_tgt  (33维 MSE) = {lm.item():.6f}")
print(f"比值 = {lc.item()/lm.item():.1f}×")
print()
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for it in range(3000):
    idx = np.random.RandomState(it).choice(256, 64, replace=True)
    qq = net(Xt[idx])
    vv = Yt[idx,:12] > -1e8
    loss = F.cross_entropy(qq[:,:12]*vv.float(), Yt[idx,:12].argmax(1)) + F.mse_loss(qq[:,12:45], Yt[idx,12:45])
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): q2 = net(Xt).numpy()
print(f"3000 steps 后:")
print(f"  loss_card={F.cross_entropy(net(Xt)[:,:12], Yt[:,:12].argmax(1)).item():.4f}")
print(f"  loss_tgt ={F.mse_loss(net(Xt)[:,12:45], Yt[:,12:45]).item():.6f}")
print(f"  目标头输出 std={q2[:,12:45].std():.4f}  牌头输出 std={q2[:,:12].std():.4f}")
print(f"  目标头 槽0 三 logits 极差均值 = {np.abs(q2[:,12:15].max(1)-q2[:,12:15].min(1)).mean():.5f}")
print(f"  → 若极差 << 1，位0/位1 的 argmax 几乎恒定位0（初始偏置决定）")
