# -*- coding: utf-8 -*-
"""P38 件B：A/A 打乱对照（决定性）——P37 件B s1 完全一致配置。

配置与 P37 s1 完全相同（值头真训练、100步=5×20、逐5步评五臂、seed 20261127、
lr1e-3、γ0.9、BC451 起点、行为=net、掩码已修）；唯一改动：每个 mini-batch
内 A = A[torch.randperm(len(A))]（保持分布、断开关联）。
判据：打乱 A 与真实 A（P37 s1 20 点）的五臂逐点差 ≤3pt → A 无可用信息；
真实 A 某代高出打乱 A ≥5pt → A 有信号。
落盘 data_rl/p38_b.log（20 点/seed 五臂表 + 逐点差）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p21_common import build_toy
from p21_bc import train_eval
from p32_vd_awr import NetVD
from p37_vh import eval_five, per_action_agreement, collect_epoch_G
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
EPOCHS = 5
INNER = 20
LR = 1e-3
GAMMA = 0.9
EVAL_N = 300
BATCH = 64
SEEDBASE = 20261127
NM = 's1'
TRUE_A = {  # P37 s1 逐 5 步五臂（真实 A）
    (1, 5): 52.3, (1, 10): 50.7, (1, 15): 50.7, (1, 20): 50.0,
    (2, 5): 49.0, (2, 10): 47.3, (2, 15): 47.0, (2, 20): 42.0,
    (3, 5): 42.7, (3, 10): 39.7, (3, 15): 38.3, (3, 20): 37.0,
    (4, 5): 32.7, (4, 10): 34.7, (4, 15): 35.7, (4, 20): 37.0,
    (5, 5): 37.7, (5, 10): 40.7, (5, 15): 39.3, (5, 20): 41.7,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': SEEDBASE, 'nm': NM,
           'epochs': EPOCHS, 'inner': INNER, 'lr': LR, 'gamma': GAMMA,
           'eval_n': EVAL_N, 'fix': 'A per-batch randperm(分布保持/关联断开)',
           'notes': 'P37 s1 同配置 + A 打乱; 判据 逐点差≤3(无信息)/≥5(有信号)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p38b] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p38b] 件0 未过 → 作废", flush=True)
        return
    sdb = SEEDBASE
    ck = 'data_rl/p21bc451_seed1.pt'
    import torch as _t
    _sd = _t.load(ck, map_location='cpu')['state_dict']
    net = NetVD(451)
    sd3 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd3['policy.weight'] = _sd['head.weight']
    sd3['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd3, strict=False)
    # 件0 断言（P37 每档带）
    import torch
    assert torch.equal(net.policy.weight, _sd['head.weight'])
    a50 = eval_five(net, sdb, 300)
    assert 49.3 <= a50 <= 55.3, f'eval_five={a50}'
    xpr = torch.from_numpy(np.random.RandomState(7).rand(64, 451)
                           .astype(np.float32))
    with torch.no_grad():
        V0 = float(net(xpr, head='value').std())
    assert V0 == 0.0
    print(f"[p38b 件0] 断言过 eval_five={a50:.1f}% V0={V0}", flush=True)
    # 值头 probe（P37 件A 同法：enc/policy 冻结、训 value 500 步）
    for name, p in net.named_parameters():
        p.requires_grad = not name.startswith('value')
    _tmp = NetVD(451)
    _tmp.load_state_dict(net.state_dict())
    w0_, g0_, samples0 = collect_epoch_G(_tmp, sdb, 0)
    rng = random.Random(44)
    gids = sorted(set(s[5] for s in samples0))
    gids = [gids[i] for i in np.random.RandomState(7).permutation(len(gids))]
    tr_g = set(gids[:max(1, int(len(gids) * 0.7))])
    tr = [(s[0], s[4]) for s in samples0 if s[5] in tr_g]
    opt_v = torch.optim.Adam(
        [p for n, p in net.named_parameters() if n.startswith('value')],
        lr=LR)
    for it in range(500):
        idx = rng.sample(range(len(tr)), min(BATCH, len(tr)))
        xs = torch.from_numpy(np.stack([tr[i][0] for i in idx])).float()
        Gt = torch.tensor([tr[i][1] for i in idx], dtype=torch.float32)
        V = net(xs, head='value')[:, 0]
        lv = F.smooth_l1_loss(V, Gt)
        opt_v.zero_grad()
        lv.backward()
        opt_v.step()
    for p in net.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    bc_ref = NetVD(451)
    bc_ref.load_state_dict(sd3, strict=False)
    points = []
    vinit = {k: v.clone() for k, v in net.state_dict().items()
             if k.startswith('value')}
    for ep in range(EPOCHS):
        tmp_net = NetVD(451)
        tmp_net.load_state_dict(net.state_dict())
        w_, g_, samples = collect_epoch_G(tmp_net, sdb, ep)
        if len(samples) == 0:
            print(f"[p38b] ep{ep+1} 无样本", flush=True)
            break
        rng2 = random.Random(42)
        for it in range(INNER):
            idx = rng2.sample(range(len(samples)), min(BATCH, len(samples)))
            xs = torch.from_numpy(np.stack(
                [samples[i][0] for i in idx])).float()
            a_sel = torch.tensor([samples[i][1] for i in idx],
                                 dtype=torch.long)
            m_b = torch.stack([samples[i][3] for i in idx])[:, :12]
            Gt = torch.tensor([samples[i][4] for i in idx],
                              dtype=torch.float32)
            V = net(xs, head='value')[:, 0]
            lv = F.smooth_l1_loss(V, Gt.detach())
            A = (Gt - V.detach())
            if A.std() > 1e-6:
                Az = (A - A.mean()) / (A.std() + 1e-8)
            else:
                Az = torch.zeros_like(A)
            # 【唯一改动】A 打乱：保持分布、断开关联
            Az = Az[torch.randperm(len(Az))]
            qp = net(xs, head='policy')[:, :12]
            log_pi = F.log_softmax(qp + m_b, dim=-1)
            log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
            lp = -(Az * log_pa).mean()
            loss = lv + lp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            if (it + 1) % 5 == 0:
                a55 = eval_five(net, sdb, 300)
                pa5 = per_action_agreement(net, bc_ref, sdb)
                points.append(((ep + 1, it + 1), a55, pa5))
                print(f"[p38b {NM}] ep{ep+1} it{it+1} A5={a55:.1f}% "
                      f"pa={pa5:.1f}% (真实A={TRUE_A.get((ep+1,it+1))})",
                      flush=True)
        snap = f'data_rl/full_dqn_p38b_{NM}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
    vend = {k: v for k, v in net.state_dict().items()
            if k.startswith('value')}
    vdisp = math.sqrt(sum(float((vend[k] - vinit[k]).pow(2).sum())
                          for k in vinit))
    # 逐点差
    diffs = []
    for (epi, iti), a_p, pa in points:
        ta = TRUE_A.get((epi, iti))
        if ta is not None:
            diffs.append((epi, iti, a_p, ta, a_p - ta))
    lines = ["[P38 件B A/A 打乱对照 s1] 20 点五臂表",
             "格式: (ep,it) 打乱A5 真实A5 差"]
    for d in diffs:
        lines.append(f"  ({d[0]},{d[1]}) {d[2]:.1f} {d[3]:.1f} {d[4]:+.1f}")
    max_abs = max((abs(d[4]) for d in diffs), default=0.0)
    max_pos = max((d[4] for d in diffs), default=-99.0)
    judge1 = max_abs <= 3.0
    judge2 = max_pos >= 5.0
    lines.append(f"max|差|={max_abs:.1f}pt ≤3 → {'A无可用信息' if judge1 else '否'}")
    lines.append(f"真实A max高出打乱={max_pos:.1f}pt ≥5 → {'A有信号' if judge2 else '否'}")
    lines.append(f"值头位移={vdisp:.4f}")
    with open('data_rl/p38_b.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()