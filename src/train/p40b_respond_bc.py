# -*- coding: utf-8 -*-
"""P40 件B：respond 接口蒸馏（仅当件A 判有杠杆后启动——已触发，s2 never −6.3pt）。

在真实自对弈决策点采集 zhu 的 respond 状态（need∈{shan,sha}、451 维 state），
标签 = RuleAI 原生 respond 是否响应（出/不出）；BC 训练 respond 头；
use_phase_action 侧【冻结在 BC451】（加载 p21bc451 ckpt、不改。
组装：use_phase=BC451 + respond=RBC。五臂 N=300 双 seed。
判据：五臂≥54.35% 保底、≥59.55% 目标。
件C：一致率双口径（合成/自对弈）——respond 头同报。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p21_bc import train_eval
from p32_vd_awr import NetVD
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300
COLLECT_GAMES = 120
BC_STEPS = 4000
LR = 1e-3
BC_ANCHOR = 54.35
BC_TARGET = 59.55


class RespondNet(nn.Module):
    """respond 头：451 维 state + 2 维 need(shan/sha) → 应否响应(2 类)。"""
    def __init__(self, in_dim=451, wid=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim + 2, wid), nn.ReLU(),
                                 nn.Linear(wid, wid), nn.ReLU())
        self.head = nn.Linear(wid, 2)
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, need):
        # need: (n,2) one-hot
        z = torch.cat([x, need], dim=1)
        return self.head(self.enc(z))


def collect_respond_data(seedbase, n_games=COLLECT_GAMES, rng_seed=9):
    """自对弈（原生 RuleAI）采 zhu 的 respond 决策点：451 state + need + label。"""
    rng = random.Random(rng_seed)
    X, Nm, Y = [], [], []
    for gi in range(n_games):
        sd = seedbase * 1000 + gi + rng.randint(0, 5000)
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.respond

        def respond(game, p, card_spec, prompt='', evt='respond'):
            # 只在 zhu 上采（agent 侧）
            if p.identity == 'zhu':
                from engine import skills as S
                need = card_spec.get('name')
                if need in ('shan', 'sha'):
                    s = seq_encode(game, p, 1)[0]
                    X.append(s)
                    Nm.append(1.0 if need == 'shan' else 0.0)
                    # label = 原生 respond 是否真的响应
                    before_hand = len(getattr(p, 'hand', []) or [])
                    r = og(game, p, card_spec, prompt, evt)
                    after_hand = len(getattr(p, 'hand', []) or [])
                    resp = 1.0 if (after_hand < before_hand) else 0.0
                    Y.append(resp)
                    return r
            return og(game, p, card_spec, prompt, evt)
        base.respond = respond
        g.strat = base
        g.run_full_game(max_rounds=100)
    return (np.stack(X).astype(np.float32),
            np.array(Nm, dtype=np.float32).reshape(-1, 1),
            np.array(Y, dtype=np.int64))


def train_respond(seedbase):
    X, Nm, Y = collect_respond_data(seedbase)
    n = len(Y)
    perm = np.random.RandomState(3000 + seedbase % 100000).permutation(n)
    ho = perm[:max(50, n // 5)]
    tr = perm[max(50, n // 5):]
    net = RespondNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    for step in range(BC_STEPS):
        idx = np.random.RandomState(9000 + step).choice(len(tr), 64,
                                                        replace=True)
        xs = torch.from_numpy(X[tr[idx]])
        nm_ = torch.from_numpy(Nm[tr[idx]])
        yt = torch.from_numpy(Y[tr[idx]])
        need_o = torch.cat([nm_, 1.0 - nm_], dim=1)
        q = net(xs, need_o)
        loss = F.cross_entropy(q, yt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    with torch.no_grad():
        need_o = torch.cat([torch.from_numpy(Nm[ho]),
                            1.0 - torch.from_numpy(Nm[ho])], dim=1)
        ph = net(torch.from_numpy(X[ho]), need_o).argmax(1).numpy()
        ho_acc = float((ph == Y[ho]).mean())
    return net, ho_acc, n


def run_game_respond(sd, bc_net, rnet, seedbase):
    rng = random.Random(sd)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og_respond = base.respond

    def respond(game, p, card_spec, prompt='', evt='respond'):
        if p.identity != 'zhu':
            return og_respond(game, p, card_spec, prompt, evt)
        from engine import skills as S
        need = card_spec.get('name')
        if need in ('shan', 'sha'):
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            nm = torch.tensor([[1.0 if need == 'shan' else 0.0]])
            need_o = torch.cat([nm, 1.0 - nm], dim=1)
            with torch.no_grad():
                q = rnet(x, need_o)
            do = int(torch.argmax(q, dim=1).item())
            if do == 0:
                return False
            combo = base._find_card_or_view(game, p, need)
            if combo is None:
                return False
            phys, virt = combo
            if virt is None:
                p.hand.remove(phys[0])
                game.discard.append(phys[0])
                p.recordRespond(phys[0])
            else:
                S.consume_view(game, p, phys)
                p.recordRespond(virt)
            game.lost_hand_card(p)
            base._record_respond(game, p, True, evt=evt)
            return True
        return og_respond(game, p, card_spec, prompt, evt)

    def use_phase(game, p):
        if p.identity != 'zhu':
            return og_use(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og_use(game, p)
        cards = act_choices(p)
        if not cards:
            return og_use(game, p)
        s = seq_encode(game, p, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = bc_net(x, head='policy')[0]
        n_card = len(cards)
        m0 = torch.full((12,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a_type = int(torch.argmax(q[:12] + m0).item())
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        for j in range(3):
            ro = float(q[12 + 3 * ci + j])
            if j == 0 and len(tgs) >= 1 and ro > 0:
                sel.append(tgs[0])
            elif j == 1 and len(tgs) >= 2 and ro > 0:
                sel.append(tgs[1])
            elif j == 2 and ro > 0:
                sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception:
            raise
        return True
    og_use = base.use_phase_action
    base.respond = respond
    base.use_phase_action = use_phase
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N, 'bc_steps': BC_STEPS,
           'collect_games': COLLECT_GAMES,
           'judge': {'保底': '五臂≥54.35%', '目标': '≥59.55%'},
           'notes': '件B respond蒸馏; use_phase冻结BC451'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p40b] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        r = RespondNet()
        print(f"[p40b] respond 头参数量="
              f"{sum(p.numel() for p in r.parameters())} (<5e8)", flush=True)
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p40b] 件0 未过 → 作废", flush=True)
        return
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        rnet, ho_acc, n_resp = train_respond(sdb)
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        _sd = torch.load(ck, map_location='cpu')['state_dict']
        bc = NetVD(DIM451)
        sd2 = {k: v for k, v in _sd.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd2['policy.weight'] = _sd['head.weight']
        sd2['policy.bias'] = _sd['head.bias']
        bc.load_state_dict(sd2, strict=False)
        wins = []
        for gi in range(N):
            sd = sdb * 1000 + gi
            wins.append(run_game_respond(sd, bc, rnet, sdb))
        a5 = 100.0 * sum(wins) / N
        print(f"[p40b {nm}] respond 决策点数={n_resp} "
              f"respond holdout acc={100*ho_acc:.1f}% "
              f"五臂 A={a5:.1f}% (>={BC_ANCHOR}?{a5>=BC_ANCHOR} "
              f">={BC_TARGET}?{a5>=BC_TARGET})", flush=True)
        with open('data_rl/p40_b.log', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'nm': nm, 'n_resp': n_resp,
                                'ho_acc': ho_acc, 'A5': a5,
                                'base_ok': a5 >= BC_ANCHOR,
                                'target_ok': a5 >= BC_TARGET},
                               ensure_ascii=False) + '\n')
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()