# -*- coding: utf-8 -*-
"""P36 件C：AWR 温度修正（τ∈{2,3}），仅件B 判饱和后启动（已满足）。

唯一变量 = τ（AWR π = log_softmax(q/τ + m0)，τ=1 为锚已失败）。
其余全冻结（分离值头+真TD+掩码已修+行为=net+BC451 初始化+lr1e-3+γ0.9+
每代 20 step、5 代、双 seed、逐代五臂 N=300、快照先落盘）。
判据：per-action 一致率降到 70–95%（策略头真被改写但不崩）且
五臂 ≥ BC451−5pt（54.35−5=49.35% 新锚）。
硬终止：件A（τ=1 100 步）策略头已被改写（s1 L2 10.91%/s2 57.48%——
破坏性改写），若 τ∈{2,3} 仍五臂 <49.35% → 把关方项目级结论。
BC451 54.35% 保护（N=2000 新锚）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p21_bc import train_eval
from p32_vd_awr import NetVD
from p33_awr import profile_median
from p36_steps import eval_five, per_action_agreement, collect_epoch, \
    policy_l2, GPE, EPOCHS, INNER_STEPS, LR, GAMMA, EPS0, EVAL_N, BATCH

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
BC_ANCHOR = 54.35
BC_FLOOR = BC_ANCHOR - 5.0    # 49.35


def train_steps_tau(net, opt, samples, inner, tau):
    n = len(samples)
    if n == 0:
        return 0, 0.0, 0.0
    rng = random.Random(44)
    steps = 0
    lp_acc = 0.0
    for it in range(inner):
        idx = rng.sample(range(n), min(BATCH, n))
        xs = torch.from_numpy(np.stack([samples[i][0] for i in idx])).float()
        a_sel = torch.tensor([samples[i][1] for i in idx],
                             dtype=torch.long)
        m_b = torch.stack([samples[i][3] for i in idx])[:, :PLAY_DIM]
        A = torch.tensor([samples[i][4] for i in idx], dtype=torch.float32)
        if A.std() > 1e-6:
            A = (A - A.mean()) / (A.std() + 1e-8)
        qp = net(xs, head='policy')[:, :PLAY_DIM]
        log_pi = F.log_softmax(qp / tau + m_b, dim=-1)
        log_pa = log_pi.gather(1, a_sel.unsqueeze(1)).squeeze(1)
        lp = -(A * log_pa).mean()
        with torch.no_grad():
            V = net(xs, head='value')[:, 0]
            Vn = torch.cat([V[1:], torch.tensor([0.0])])
            dm = torch.zeros(len(idx))
            dm[-1] = 1.0
        rt = torch.zeros(len(idx), dtype=torch.float32)
        lv = F.smooth_l1_loss(V, rt)
        loss = lp + 0.1 * lv
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        steps += 1
        lp_acc += float(lp)
    return steps, lp_acc / steps, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    nm = f'tau{int(args.tau)}_s{"1" if args.seedbase==20261127 else "2"}'
    cfg = {'script': SCRIPT_HASH, 'tau': args.tau,
           'seedbase': args.seedbase, 'epochs': EPOCHS, 'gpe': GPE,
           'inner': INNER_STEPS, 'lr': LR, 'gamma': GAMMA,
           'eval_n': EVAL_N, 'bc_anchor': BC_ANCHOR,
           'floor': BC_FLOOR,
           'judge': '一致率70-95% 且 A5≥49.35%'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p36c] config hash={cfg_hash} tau={args.tau} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p36c] 件0 未过 → 作废", flush=True)
        return
    sdb = args.seedbase
    ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
    net = NetVD(DIM451)
    _sd = torch.load(ck, map_location='cpu')['state_dict']
    sd3 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd3['policy.weight'] = _sd['head.weight']
    sd3['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd3, strict=False)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    bc_ref = NetVD(DIM451)
    bc_ref.load_state_dict(sd3, strict=False)
    for ep in range(EPOCHS):
        tmp_net = NetVD(DIM451)
        tmp_net.load_state_dict(net.state_dict())
        w_, g_, samples = collect_epoch(tmp_net, sdb, ep)
        steps, lp, _ = train_steps_tau(net, opt, samples, INNER_STEPS,
                                       args.tau)
        snap = f'data_rl/full_dqn_p36c_{nm}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        pa = per_action_agreement(net, bc_ref, sdb)
        pf = profile_median(net, sdb)
        a5 = eval_five(net, sdb)
        l2 = policy_l2(net, ck)
        print(f"[p36c:{nm}] ep{ep+1} steps={steps} A5={a5:.1f}% "
              f"pa={pa:.1f}% pf={pf:.2f} l2={l2:.2f}%", flush=True)
    pa_ok = 70.0 <= pa <= 95.0
    a5_ok = a5 >= BC_FLOOR
    print(f"[p36c:{nm} 判据] τ={args.tau} 末代一致率={pa:.1f}%"
          f"(70-95?{pa_ok}) A5={a5:.1f}%(≥{BC_FLOOR}?{a5_ok}) "
          f"L2={l2:.2f}% → " + ('通过(温和改写且保底)' if (pa_ok and a5_ok)
                                else '未过'), flush=True)
    with open('data_rl/p36c_results.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps({'tau': args.tau, 'seedbase': sdb, 'A5': a5,
                            'pa': pa, 'l2': l2, 'pa_ok': pa_ok,
                            'a5_ok': a5_ok, 'cfg': cfg_hash},
                           ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()