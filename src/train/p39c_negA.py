# -*- coding: utf-8 -*-
"""P39 件C：−A 臂（2026-11-15 执行令；配置与 P38 件B s1 完全一致）。

P38 件B s1 同配置（值头真训练、100 步=5×20、逐 5 步评五臂、seed 20261127、
lr1e-3、γ0.9、BC451 起点、行为=net、掩码已修）；唯一改动 A = −A。
判据：−A 也掉到 ≈33% → BC451 脆弱，任何系统性漂移都伤；
      −A 保持 ≥49% 或上升 → A 的方向确实反了，回查 reward 符号与塑形口径。
落盘 data_rl/p39_c.log（20 点五臂表 + grad_norm/cos）。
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': SEEDBASE, 'nm': NM,
           'epochs': EPOCHS, 'inner': INNER, 'lr': LR, 'gamma': GAMMA,
           'fix': 'A = −A（P38 件B s1 同配置）',
           'judge': '−A≈33%→BC451脆弱; −A≥49%→A方向反了'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p39c] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p39c] 件0 未过 → 作废", flush=True)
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
    import torch
    assert torch.equal(net.policy.weight, _sd['head.weight'])
    a50 = eval_five(net, sdb, 300)
    assert 49.3 <= a50 <= 55.3, f'eval_five={a50}'
    xpr = torch.from_numpy(np.random.RandomState(7).rand(64, 451)
                           .astype(np.float32))
    with torch.no_grad():
        V0 = float(net(xpr, head='value').std())
    assert V0 == 0.0
    print(f"[p39c 件0] 断言过 eval_five={a50:.1f}% V0={V0}", flush=True)
    # 值头 probe（同 P37/P38）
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
    for ep in range(EPOCHS):
        tmp_net = NetVD(451)
        tmp_net.load_state_dict(net.state_dict())
        w_, g_, samples = collect_epoch_G(tmp_net, sdb, ep)
        if len(samples) == 0:
            print(f"[p39c] ep{ep+1} 无样本", flush=True)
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
            # 【唯一改动】A = −A
            Az = -Az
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
                print(f"[p39c {NM}] ep{ep+1} it{it+1} A5={a55:.1f}% "
                      f"pa={pa5:.1f}%", flush=True)
        snap = f'data_rl/full_dqn_p39c_{NM}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
    lines = ["[P39 件C −A 臂 s1] 20 点五臂表 (ep,it) A5 pa"]
    for (e, i), a5, pa in points:
        lines.append(f"  ({e},{i}) {a5:.1f} {pa:.1f}")
    if points:
        a5s = [p[1] for p in points]
        final = a5s[-1]
        judge1 = final <= 35.0
        judge2 = final >= 49.0
        lines.append(f"末点 A5={final:.1f}% → "
                     f"−A≈33%?(BC451脆弱)={judge1} "
                     f"−A≥49%?(A方向反)={judge2}")
        print(f"[p39c 判据] 末 A5={final:.1f}% 脆弱={judge1} 方向反={judge2}",
              flush=True)
    with open('data_rl/p39_c.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()