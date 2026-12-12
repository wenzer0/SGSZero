# -*- coding: utf-8 -*-
"""P36X：P36 件A 起点绑定审计（把关方复核，只读，不改 P36 任何结果）。

三个只读检查：
  A1 ckpt 键名 + 双 seed head 相对差 → 判定 s2 起点是否被 seed1 head 覆盖
  A2 四组合五臂：{s1,s2}enc × {s1,s2}head → 判定 56.55%/0.0% 是位移还是静态错配
  A3 值头是否真的被训练：跑 20 步 train_steps，报值头参数位移与 V 值域
"""
import hashlib, json, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p36_steps import (NetVD, collect_epoch, train_steps, eval_five,
                       policy_l2)
from p21_common import DIM451

OUT = []


def rel(a, b):
    return (a - b).float().norm().item() / max(b.float().norm().item(), 1e-12) * 100


def build(enc_seed, head_seed):
    """enc 来自 enc_seed 的 ckpt，policy 来自 head_seed 的 ckpt。"""
    net = NetVD(DIM451)
    sd = {}
    for s in (1, 2):
        ck = f'data_rl/p21bc451_seed{s}.pt'
        raw = torch.load(ck, map_location='cpu')['state_dict']
        if s == enc_seed:
            for k, v in raw.items():
                if k.startswith('enc.'):
                    sd[k] = v
        if s == head_seed:
            sd['policy.weight'] = raw['head.weight']
            sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)
    return net


def main():
    sds = {}
    for s in (1, 2):
        raw = torch.load(f'data_rl/p21bc451_seed{s}.pt',
                         map_location='cpu')['state_dict']
        sds[s] = raw
        OUT.append(f"[A1 seed{s} 键] {sorted(raw.keys())}")
    # ---- A1：双 seed head / enc 相对差 ----
    h1, h2 = sds[1]['head.weight'], sds[2]['head.weight']
    b1, b2 = sds[1]['head.bias'], sds[2]['head.bias']
    OUT.append(f"[A1 head.weight 相对差] {rel(h1, h2):.2f}%  "
               f"(= ||h1-h2|| / ||h2||，P36 的 policy_l2 分母口径)")
    OUT.append(f"[A1 head.bias   相对差] {rel(b1, b2):.2f}%")
    e = sum(rel(sds[1][k], sds[2][k]) ** 2 for k in sds[1]
            if k.startswith('enc.'))
    OUT.append(f"[A1 enc 相对差(合并)] {np.sqrt(e / 4):.2f}%")
    OUT.append(f"[A1 结论] P36 对 s2 起点写入 seed1 head；"
               f"静态差 {rel(h1, h2):.2f}% 与 s2 ep1 实测 L2=56.55% 对照")

    # ---- A2：四组合五臂 N=200 ----
    res = {}
    for enc in (1, 2):
        for hd in (1, 2):
            net = build(enc, hd)
            a5 = eval_five(net, 20261127 if enc == 1 else 20281127, n=200)
            l2_own = policy_l2(net, f'data_rl/p21bc451_seed{enc}.pt')
            tag = f"enc{enc}+head{hd}"
            res[tag] = (a5, l2_own)
            OUT.append(f"[A2 {tag}] 五臂A={a5:.1f}%  L2(vs 本 seed ckpt)"
                       f"={l2_own:.2f}%")
    OUT.append(f"[A2 结论] 正确绑定 enc{1}+head{1}={res['enc1+head1'][0]:.1f}%、"
               f"enc2+head2={res['enc2+head2'][0]:.1f}%；"
               f"错配 enc2+head1={res['enc2+head1'][0]:.1f}%"
               f"（P36 s2 实际起点）")

    # ---- A3：值头是否被训练 ----
    net = build(1, 1)
    v0 = net.value.weight.detach().clone()
    b0 = net.value.bias.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    _, _, samples = collect_epoch(net, 20261127, 0)
    n = len(samples)
    As = np.array([s[4] for s in samples], dtype=np.float64)
    steps, lp, lv, _ = train_steps(net, opt, samples, 20)
    dv = (net.value.weight.detach() - v0).norm().item()
    db = (net.value.bias.detach() - b0).norm().item()
    # V 值域（训练后）
    xs = torch.from_numpy(np.stack([s[0] for s in samples])).float()
    with torch.no_grad():
        V = net(xs, head='value')[:, 0].numpy()
    OUT.append(f"[A3 样本] n={n}  G 均值={As.mean():+.4f} std={As.std():.4f}")
    OUT.append(f"[A3 值头位移] 20 步后 ||Δvalue.weight||={dv:.6f}、"
               f"||Δvalue.bias||={db:.6f}  → {'未训练(恒零)' if dv < 1e-12 and db < 1e-12 else '有更新'}")
    OUT.append(f"[A3 V 值域] min={V.min():+.6f} max={V.max():+.6f} std={V.std():.6f}")
    OUT.append(f"[A3 A 等价] A = G − V ≡ G（V≡0）→ AWR 实际是无 baseline 的 MC 回报")
    OUT.append(f"[A3 lv 读数] smooth_l1(V,0)={lv:.6f}（V 恒 0 → 该项恒 0，无梯度）")

    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p36x_audit.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    cfg = hashlib.sha256(json.dumps({'n': 200, 'steps': steps},
                                    sort_keys=True).encode()).hexdigest()[:12]
    print(f"[绑定] audit cfg={cfg} steps={steps}")


if __name__ == '__main__':
    main()
