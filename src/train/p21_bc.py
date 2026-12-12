# -*- coding: utf-8 -*-
"""P21 零成本诊断 + 通道 A（BC 451/363 维）——2026-11-15 执行令。

零成本诊断（同批交齐、不设闸门）：
  (a) 451 维在 45 槽【双头】（type + tgt 位）holdout（P20 件B 只测 type 头）；
  (b) 手牌 1–12 张候选数>11 截断率（整数分母）；
  (c) 363 维（去 8 优先级维）holdout 对照 —— 判优先级维是否承重；
  (d) 451 维网络参数量实际整数。
通道 A（BC，451 维）：451 维谱上蒸馏直接重测 P17A——谱/标签整数分母/
固定冻结集不重切；三级门槛：① 追平 a 格 42.0/45.3%（配对 CI 含 0）、
② 追平 prior 57.3/59.3%、③ 超越 prior（CI 下界>0）；主判据 vs ε 照报。
阳性对照硬前置：件0 玩具（前 9 维精确 one-hot argmax）train≥99%/
holdout≥95%，否则本档读数作废。件0 更换玩具双记录留档（沿用 P20 已证
one-hot 玩具；原 first-true toy 因 one-hot 构造缺清零导致 holdout 上限
92% 已弃用并记录）。
跨运行比较（451 vs P16 60 维）用两样本独立 CI，不用逐局配对。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from p21_common import build_seq_dataset, build_toy, DIM451, DIM363
from p18_fit import mcnemar_p, ci_of
from p7_eval import run_rule, run_eps
from p17b_fix_train import prior_decide
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
W = 256
BATCH = 128
LR = 1e-3
STEPS = 6000
TOY_STEPS = 3000
N = 20000


def paired(wa, wb, seed=9990):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    diffs = [u - v for u, v in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return {'point': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00), 'mcnemar': mcnemar_p(c10, c01)}


def two_sample_ci(a, b, seed=1111):
    """两样本独立 CI（跨运行比较专用，非逐局配对）。"""
    n = len(a)
    m = len(b)
    rng = random.Random(seed)
    bs = sorted((rng.choice(a).item() if hasattr(rng.choice(a), 'item')
                 else rng.choice(a)) - (rng.choice(b).item()
                                        if hasattr(rng.choice(b), 'item')
                                        else rng.choice(b))
                for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


class NetIn(nn.Module):
    def __init__(self, in_dim, wid=W, out=45):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, wid), nn.ReLU(),
                                 nn.Linear(wid, wid), nn.ReLU())
        self.head = nn.Linear(wid, out)
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.enc(x))


def train_eval(X, T, B, steps, seedbase, in_dim, return_pho=False,
               return_net=False):
    n = len(X)
    perm = np.random.RandomState(3000 + seedbase % 100000).permutation(n)
    ho = perm[:max(400, n // 5)]
    tr = perm[max(400, n // 5):]
    Xtr, Ttr, Btr = X[tr], T[tr], B[tr]
    Xho, Tho, Bho = X[ho], T[ho], B[ho]
    net = NetIn(in_dim)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xtr_t = torch.from_numpy(Xtr)
    for step in range(steps):
        idx = np.random.RandomState(9000 + step).choice(len(tr), BATCH,
                                                        replace=True)
        xs = torch.from_numpy(Xtr[idx])
        lt = torch.from_numpy(Ttr[idx])
        lb = torch.from_numpy(Btr[idx])
        q = net(xs)
        loss = F.cross_entropy(q[:, :12], lt)
        ci_eff = torch.where(lt == 11, torch.zeros_like(lt), lt).long()
        bit_idx = torch.tensor([[12 + 3 * ci_eff[i].item() + j
                                 for j in range(3)]
                                for i in range(len(lt))],
                               dtype=torch.long)
        bits = q.gather(1, bit_idx)
        mb = (lt != 11).float().unsqueeze(1).expand(-1, 3)
        loss_bits = (F.binary_cross_entropy_with_logits(bits, lb,
                                                        reduction='none')
                     * mb).sum() / max(1.0, mb.sum())
        loss = loss + loss_bits
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    net.eval()
    with torch.no_grad():
        ptr = net(Xtr_t)[:, :12].argmax(1).numpy()
        pho = net(torch.from_numpy(Xho))[:, :12].argmax(1).numpy()
        # 双头：tgt 位按预测 type 的 ci 取 3 位 sigmoid>0
        qho = net(torch.from_numpy(Xho))
        qi = np.clip(pho, 0, 11)
        bit_pred = np.zeros((len(pho), 3))
        for i in range(len(pho)):
            if qi[i] < 11:
                raw = qho[i, 12 + 3 * qi[i]:12 + 3 * qi[i] + 3].numpy()
                bit_pred[i] = (raw > 0).astype(float)
        bit_ok = (qi < 11)
        tgt_acc = float((np.abs(bit_pred[bit_ok].sum(1) -
                                Bho[bit_ok].sum(1)) < 0.5).mean()) \
            if bit_ok.sum() > 0 else 1.0
    tr_acc = float((ptr == Ttr).mean())
    ho_acc = float((pho == Tho).mean())
    if return_net:
        return (tr_acc, ho_acc, tgt_acc), net
    if return_pho:
        return tr_acc, ho_acc, tgt_acc, pho, Tho, Bho
    return tr_acc, ho_acc, tgt_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'width': W, 'batch': BATCH, 'lr': LR,
           'steps': STEPS, 'toy_steps': TOY_STEPS, 'n': N,
           'dim451': DIM451, 'dim363': DIM363,
           'toy': '前9维精确one-hot argmax (双记录: 原first-true toy因one-hot'
                  '缺清零holdout上限92%已弃用)',
           'ladder': ['①追平a格42.0/45.3%(CI含0)', '②追平prior57.3/59.3%',
                      '③超越prior(CI下界>0)=项目目标'],
           'pos_ctrl': '硬前置: toy train≥99% 且 holdout≥95%, 否则作废'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p21] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = NetIn(DIM451)
        print(f"[p21] 451维网络参数量={sum(p.numel() for p in n.parameters())}"
              f" (<5e8)", flush=True)
        return
    t0 = time.time()
    out = []
    # ---------- 件0：阳性对照（硬前置） ----------
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, TOY_STEPS, 20261127, 60)
    pos_ok = tr0 >= 0.99 and ho0 >= 0.95
    out.append(f"[件0] toy train={100*tr0:.1f}% holdout={100*ho0:.1f}% "
               f"pos_ok={'✓' if pos_ok else '✗'}")
    print(f"[p21 件0] toy={100*tr0:.1f}/{100*ho0:.1f} pos_ok={pos_ok}",
          flush=True)
    if not pos_ok:
        print("[p21] 阳性对照未过 → 本批读数作废", flush=True)
        return
    # ---------- 诊断 (b)：候选截断率 ----------
    trunc_all = {'over11': 0, 'denom': 0}
    for sdb in (20261127, 20281127):
        _, _, _, trc = build_seq_dataset(sdb, 20000,
                                         rng_seed=5000 + sdb % 1000)
        trunc_all['over11'] += trc['over11']
        trunc_all['denom'] += trc['denom']
    out.append(f"[诊断b 截断] 候选>11 次数="
               f"{trunc_all['over11']}/{trunc_all['denom']}="
               f"{100.0*trunc_all['over11']/trunc_all['denom']:.2f}%")
    print(f"[p21 诊断b] 截断率 {trunc_all['over11']}/"
          f"{trunc_all['denom']}", flush=True)
    # ---------- 诊断 (a)(c)：451 双头 & 363 对照 ----------
    diag = {}
    saved = {}
    for sdb in (20261127, 20281127):
        X451, T451, B451, _ = build_seq_dataset(sdb, N,
                                                rng_seed=5000 + sdb % 1000)
        r451, net451 = train_eval(X451, T451, B451, STEPS, sdb, DIM451,
                                  return_net=True)
        ck = f'data_rl/p21bc451_seed{1 if sdb == 20261127 else 2}.pt'
        torch.save({'state_dict': net451.state_dict()}, ck)
        saved[sdb] = ck
        X363, T363, B363, _ = build_seq_dataset(sdb, N,
                                                rng_seed=5000 + sdb % 1000,
                                                with_prior=0)
        r363 = train_eval(X363, T363, B363, STEPS, sdb, DIM363)
        diag[sdb] = {'451': r451, '363': r363}
        out.append(f"[诊断a seed{sdb}] 451维 type/holdout/tgt位 = "
                   f"{100*r451[0]:.1f}%/{100*r451[1]:.1f}%/{100*r451[2]:.1f}%")
        out.append(f"[诊断c seed{sdb}] 363维 type/holdout/tgt位 = "
                   f"{100*r363[0]:.1f}%/{100*r363[1]:.1f}%/{100*r363[2]:.1f}%")
        print(f"[p21 诊断 seed{sdb}] 451 ho={100*r451[1]:.1f}% "
              f"tgt={100*r451[2]:.1f}% | 363 ho={100*r363[1]:.1f}% "
              f"tgt={100*r363[2]:.1f}%", flush=True)
        print(f"[p21] 保存 BC451 ckpt={ck}", flush=True)
    out.append(f"[通道A 拟合读数] 451 维 type holdout 双 seed 见诊断a；"
               f"引擎三级门槛评估交 p21_bc_ladder.py（同批 N=300, "
               f"ckpt={saved.get(20261127)}/{saved.get(20281127)}）")
    text = "\n".join(out)
    with open('data_rl/p21_diag.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()