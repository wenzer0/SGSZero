# -*- coding: utf-8 -*-
"""P37V：抽查 P37 报的五臂与一致率（从落盘 ckpt 复算，验证读数可复核性）。"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from p37_vh import NetVD, eval_five, per_action_agreement
from p21_common import DIM451

OUT = []


def load_bc(seed):
    raw = torch.load(f'data_rl/p21bc451_seed{seed}.pt',
                     map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd = {k: v for k, v in raw.items() if k.startswith('enc.')}
    sd['policy.weight'] = raw['head.weight']
    sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)
    return net


for nm, sdb, seed in (('s1', 20261127, 1), ('s2', 20281127, 2)):
    bc_ref = load_bc(seed)
    for ep in (1, 5):
        net = NetVD(DIM451)
        net.load_state_dict(torch.load(
            f'data_rl/full_dqn_p37_{nm}.jsonl.ep{ep}.pt',
            map_location='cpu')['state_dict'], strict=False)
        a5 = eval_five(net, sdb, 300)
        pa = per_action_agreement(net, bc_ref, sdb)
        OUT.append(f"[{nm} ep{ep}] 五臂A={a5:.1f}% 一致率={pa:.1f}%")

text = "\n".join(OUT)
print(text)
with open('data_rl/p37v_verify.log', 'w', encoding='utf-8') as f:
    f.write(text + "\n")
