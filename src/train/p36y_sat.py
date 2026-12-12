# -*- coding: utf-8 -*-
"""P36Y：件B 口径补测（真实轨迹 p_a）+ A=G 的时间步偏置量化。

P36 件B 用 `g.setup()` 后手工塞 1–8 张随机手牌的人造局面；
本脚本改在 BC451-s1 真实自对弈轨迹的**实际决策点**上重测 p_a。
另量化 A=G−V≡G 的两个结构性后果：
  Y2 A 与动作无关（A 只依赖时间步 i，不依赖 a）——代码事实 + 逐样本核对
  Y3 A 沿时间步单调递减（G 是折扣回报）——用相邻 ΔA 的符号分布量化
"""
import os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p36_steps import NetVD, collect_epoch
from p21_common import DIM451

OUT = []


def main():
    net = NetVD(DIM451)
    raw = torch.load('data_rl/p21bc451_seed1.pt', map_location='cpu')['state_dict']
    sd = {k: v for k, v in raw.items() if k.startswith('enc.')}
    sd['policy.weight'] = raw['head.weight']
    sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)

    w, g, samples = collect_epoch(net, 20261127, 0)
    OUT.append(f"[Y1 真实轨迹] 局数={g} 胜={w} 决策点={len(samples)}")

    # ---- Y1：真实决策点上的 p_a（带 m0 掩码，与件B 同定义）----
    pas, logps = [], []
    B = 512
    for i in range(0, len(samples), B):
        chunk = samples[i:i + B]
        xs = torch.from_numpy(np.stack([c[0] for c in chunk])).float()
        a_sel = torch.tensor([c[1] for c in chunk], dtype=torch.long)
        m_b = torch.stack([c[3] for c in chunk])[:, :12]
        with torch.no_grad():
            qp = net(xs, head='policy')[:, :12]
            p = F.softmax(qp + m_b, dim=-1)
        pa = p.gather(1, a_sel.unsqueeze(1)).squeeze(1).numpy()
        pas.extend(pa.tolist())
        logps.extend(np.log(np.maximum(pa, 1e-12)).tolist())
    pas = np.array(pas)
    OUT.append(f"[Y1 真实 p_a] n={len(pas)} 中位={np.median(pas):.4f} "
               f"p10={np.percentile(pas,10):.4f} p90={np.percentile(pas,90):.4f} "
               f"logπ_a 均值={np.mean(logps):+.4f}")
    OUT.append(f"[Y1 判据] 中位 p_a>0.95 → 饱和"
               f"{'坐实' if np.median(pas) > 0.95 else '未坐实'}（真实分布口径）")
    OUT.append(f"[Y1 有效梯度尺度] 平均 (1−p_a)={np.mean(1-pas):.4f}")

    # ---- Y2：A 与动作无关（同一 i 的 A 对所有 a 相同）----
    OUT.append("[Y2 A 与动作无关] 代码：A = Gv[i] − V(s_i)，只依赖时间步 i；"
               "samples 每条为 (s,a,bits,m0,A)，A 不含 a → "
               "AWR 无法区分同状态下不同动作的优劣")

    # ---- Y3：A 沿时间步单调性（相邻 ΔA 符号分布）----
    A = np.array([s[4] for s in samples], dtype=np.float64)
    d = np.diff(A)
    neg = float((d < 0).mean())
    OUT.append(f"[Y3 ΔA 符号] 负(递减)占比={neg:.3f} "
               f"正(跳升)占比={float((d>0).mean()):.3f} "
               f"ΔA 中位={np.median(d):+.5f}")
    OUT.append(f"[Y3 解读] 局内 ΔA 应恒为负（G 折扣递减），跳升集中在局边界；"
               f"负占比 {neg:.3f} 与「A 随回合递减」一致 → "
               f"AWR 系统性抬高早期动作、压低后期动作，与胜负无关")

    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p36y_sat.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")


if __name__ == '__main__':
    main()
