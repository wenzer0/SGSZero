# -*- coding: utf-8 -*-
"""P38 件C 扩展：分歧局胜率差（BC vs prior 在分歧决策局上的主胜对比）。

在 prior 决策点上标记「分歧局」（某局至少一次 prior≠BC451 的 type 决策），
对分歧局同 seed 双跑：BC451 全程 vs prior_decide 全程，报分歧局子集的
BC 主胜 vs prior 主胜 + 配对 2×2 + McNemar。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300


def detect_divergent(seedbase, m=300):
    """返回分歧局 seed 列表：该局内至少一次 prior type ≠ BC451 type。"""
    ck = f'data_rl/p21bc451_seed{"1" if seedbase==20261127 else "2"}.pt'
    _sd = torch.load(ck, map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd2 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd2['policy.weight'] = _sd['head.weight']
    sd2['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd2, strict=False)
    div = []
    for gi in range(m):
        sd = seedbase * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        has_div = [False]

        def div_mark(game, p, net, mark):
            nonlocal has_div
            if p.identity != 'zhu':
                return
            cards = act_choices(p)
            if not cards:
                return
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            pr = prior_decide(game, p)
            a_pr = pr[0] if pr is not None else 11
            if a_bc != a_pr:
                mark[0] = True

        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            div_mark(game, p, net, has_div)
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        if has_div[0]:
            div.append(sd)
    return div


def run_arm(sd, kind, bc_net):
    rng = random.Random(sd)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        if kind == 'prior':
            pr = prior_decide(game, p)
            if pr is None:
                return False
            ci, bits = pr
        else:
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc_net(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            ci = int(torch.argmax(q[:12] + m0).item())
            bits = None
            if ci < 11 and ci < n_card:
                tgs = _lt(game, p, cards[ci])
                bt = []
                for j in range(3):
                    ro = float(q[PLAY_DIM + 3 * ci + j])
                    v = 0.0
                    if j == 0 and len(tgs) >= 1:
                        v = 1.0 if ro > 0 else 0.0
                    elif j == 1 and len(tgs) >= 2:
                        v = 1.0 if ro > 0 else 0.0
                    elif j == 2:
                        v = 1.0 if ro > 0 else 0.0
                    bt.append(v)
                bits = tuple(int(b) for b in bt)
        if ci == 11 or ci >= len(cards):
            return False
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        if bits is None or len(bits) != 3:
            bits = (1 if len(tgs) >= 1 else 0,
                    1 if len(tgs) >= 2 else 0, 1)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception:
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'notes': '件C 扩展: 分歧局 BC vs prior 双跑主胜差'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p38c] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        _sd = torch.load(ck, map_location='cpu')['state_dict']
        bc = NetVD(DIM451)
        sd2 = {k: v for k, v in _sd.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd2['policy.weight'] = _sd['head.weight']
        sd2['policy.bias'] = _sd['head.bias']
        bc.load_state_dict(sd2, strict=False)
        div = detect_divergent(sdb, m=N)
        wb, wp = [], []
        for sd in div:
            wb.append(run_arm(sd, 'bc', bc))
            wp.append(run_arm(sd, 'prior', bc))
        nd = len(div)
        if nd == 0:
            print(f"[p38c {nm}] 无分歧局", flush=True)
            continue
        c10 = sum(1 for u, v in zip(wb, wp) if u == 1 and v == 0)
        c01 = sum(1 for u, v in zip(wb, wp) if u == 0 and v == 1)
        c11 = sum(1 for u, v in zip(wb, wp) if u == 1 and v == 1)
        c00 = nd - c10 - c01 - c11
        pt = 100.0 * (c10 - c01) / nd
        rng = random.Random(sdb)
        diffs = [u - v for u, v in zip(wb, wp)]
        bs = sorted(sum(rng.choice(diffs) for _ in diffs) / nd
                    for _ in range(2000))
        ci = (100.0 * bs[100], 100.0 * bs[1900])
        out = f"[p38c {nm}] 分歧局={nd}/{N} BC主胜=" \
            f"{100*sum(wb)/nd:.1f}% prior主胜={100*sum(wp)/nd:.1f}% " \
            f"点差={pt:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] " \
            f"2×2({c11},{c10},{c01},{c00}) "
        print(out, flush=True)
        with open('data_rl/p38_c.log', 'a', encoding='utf-8') as f:
            f.write(out + "\n")


if __name__ == '__main__':
    main()