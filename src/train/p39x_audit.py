# -*- coding: utf-8 -*-
"""P39X：三组只读复核（不改 P39 任何结果）。

X1 【合成口径】BC451 与 BC459 在**同一批全新合成 holdout** 上的动作准确率
   → 若 BC451 也 ≈96%，则「补血量提升模仿」为 0，96.6% 只是合成集上限
X2 【真实口径】BC451 与 BC459 在**真实自对弈决策点**上与教师 prior 的一致率
   → 合成 96% vs 真实 78% 的落差 = 分布错配量
X3 【位移口径】三条臂（打乱 p38b / +A p37 / −A p39c）末代相对 BC451 的 L2
   → 检验「打乱臂是自相抵消的小净位移」这一解释，判定「BC451 脆弱」是否被排除
"""
import os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices
from p21_common import seq_encode, DIM451
from p21_bc import NetIn
from p20_three import NetIn as NetInHead
from p39b_bc459 import build_459, DIM459, seq_encode459
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

OUT = []


def load451(seed):
    raw = torch.load(f'data_rl/p21bc451_seed{seed}.pt',
                     map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd = {k: v for k, v in raw.items() if k.startswith('enc.')}
    sd['policy.weight'] = raw['head.weight']
    sd['policy.bias'] = raw['head.bias']
    net.load_state_dict(sd, strict=False)
    return net


def load459(seed):
    net = NetInHead(DIM459)
    net.load_state_dict(torch.load(f'data_rl/p39bc459_seed{seed}.pt',
                                   map_location='cpu')['state_dict'],
                        strict=False)
    return net


def acc_459(X, T):
    net = load459(1)
    with torch.no_grad():
        p = net(torch.from_numpy(X), head='play')[:, :12].argmax(1).numpy()
    return float((p == T).mean())


def main():
    # ---------- X1 合成口径：同一批全新 holdout ----------
    X, T, B = build_459(20261227, 4000, rng_seed=7777)
    net459 = load459(1)
    with torch.no_grad():
        p459 = net459(torch.from_numpy(X), head='play')[:, :12].argmax(1).numpy()
    net451 = load451(1)
    X451 = torch.from_numpy(X[:, :DIM451])
    with torch.no_grad():
        q451 = net451(X451, head='policy')[:, :12]
    p451 = q451.argmax(1).numpy()
    OUT.append(f"[X1 全新合成 holdout n={len(T)}] BC451 acc="
               f"{100*(p451==T).mean():.2f}%  BC459 acc="
               f"{100*(p459==T).mean():.2f}%")
    OUT.append(f"[X1 两者互一致] {100*(p451==p459).mean():.2f}%  "
               f"标签分布 skip 占比={100*(T==11).mean():.1f}%")

    # ---------- X2 真实口径：真实自对弈决策点上与教师一致率 ----------
    for nm, net, dim in (('BC451', net451, 451), ('BC459', net459, 459)):
        ag = tot = 0
        for gi in range(120):
            sd = 20261127 * 1000 + gi
            rng = random.Random(sd)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action

            def cupa(game, p):
                nonlocal ag, tot
                if p.identity != 'zhu':
                    return og(game, p)
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                if dim == 451:
                    s = seq_encode(game, p, 1)[0]
                else:
                    s = seq_encode459(game, p)
                x = torch.from_numpy(s).unsqueeze(0)
                with torch.no_grad():
                    q = net(x, head='policy' if dim == 451 else 'play')[0]
                n_card = len(cards)
                m0 = torch.full((12,), -1e9)
                for k in range(n_card):
                    m0[k] = 0.0
                m0[11] = 0.0
                a = int(torch.argmax(q[:12] + m0).item())
                pr = prior_decide(game, p)
                a_pr = pr[0] if pr is not None else 11
                tot += 1
                if a == a_pr:
                    ag += 1
                return og(game, p)
            base.use_phase_action = cupa
            g.strat = base
            g.run_full_game(max_rounds=100)
        OUT.append(f"[X2 {nm} 真实口径] 与教师一致率="
                   f"{100*ag/max(1,tot):.2f}% ({ag}/{tot})")

    # ---------- X3 三臂位移 ----------
    ref = torch.load('data_rl/p21bc451_seed1.pt',
                     map_location='cpu')['state_dict']

    def l2(sd, tag):
        num = den = 0.0
        for k in ('enc.0.weight', 'enc.0.bias', 'enc.2.weight', 'enc.2.bias'):
            d = (sd[k] - ref[k]).float().norm().item()
            num += d * d
            den += ref[k].float().norm().item() ** 2
        dw = (sd['policy.weight'] - ref['head.weight']).float().norm().item()
        db = (sd['policy.bias'] - ref['head.bias']).float().norm().item()
        num += dw * dw + db * db
        den += ref['head.weight'].float().norm().item() ** 2 + \
            ref['head.bias'].float().norm().item() ** 2
        return 100 * (num / max(den, 1e-12)) ** 0.5

    for tag, ck in (('打乱A p38b', 'data_rl/full_dqn_p38b_s1.jsonl.ep5.pt'),
                    ('+A p37s1', 'data_rl/full_dqn_p37_s1.jsonl.ep5.pt'),
                    ('−A p39c', 'data_rl/full_dqn_p39c_s1.jsonl.ep5.pt')):
        sd = torch.load(ck, map_location='cpu')['state_dict']
        OUT.append(f"[X3 {tag}] 末代 L2(vs BC451)={l2(sd, tag):.2f}%")

    text = "\n".join(OUT)
    print(text)
    with open('data_rl/p39x_audit.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")


if __name__ == '__main__':
    main()
