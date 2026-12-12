# -*- coding: utf-8 -*-
"""P16 sweep 判据 10 分支②：ep20/40 vs ep120 的 A 臂主胜同批逐局配对。
复用已训练快照，在固定强对手五臂 A 臂位置重跑并保存逐局 winner，
然后按 ep 配对（同 seed 序列）求点差 CI + 2×2 + McNemar。
零训练、不改权重；异常显式抛出（禁止 try 吞）。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, _lt
from p16_mt_net import FullBCMT, PLAY_DIM
from p7_full_bc import state60
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def m_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        pg = 0.5 ** n
    return min(1.0, 2 * min(pg, 1.0))


def ci_of(diffs, seed=3131):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def run_a(ckpt, seed):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = FullBCMT(60)
    net.load_state_dict(sd)
    net.eval()
    rng = random.Random(seed)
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
        x = torch.from_numpy(state60(game, p)).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='play')[0]
        n_card = len(cards)
        mask_type = torch.full((PLAY_DIM,), -1e9)
        for k in range(n_card):
            mask_type[k] = 0.0
        mask_type[11] = 0.0
        a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        tgt_bits = []
        for j in range(3):
            val = 0.0
            if j == 0 and len(tgs) >= 1:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 1 and len(tgs) >= 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            tgt_bits.append(val)
        sel = []
        if tgt_bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if tgt_bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if tgt_bits[2]:
            sel.append(p)
        game.use_card(p, pick, sel, as_card=pick)   # 异常显式抛出
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'env_hash': '270fe99418e0',
           'note': '判据10分支②: ep20/40 vs ep120 A臂主胜同批逐局配对'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    if args.dry_run:
        print(f"[pair] config hash={cfg_hash}")
        return
    tpl = f'data_rl/full_dqn_p16_seed{args.seed}.jsonl.ep{{}}.pt'
    wins = {}
    for ep in (20, 40, 120):
        w = []
        for gi in range(args.N):
            w.append(run_a(tpl.format(ep), args.seedbase * 1000 + gi))
        wins[ep] = w
    out = []
    for ep in (20, 40):
        wa, wb = wins[ep], wins[120]
        c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
        c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
        c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
        c00 = args.N - c10 - c01 - c11
        diffs = [u - v for u, v in zip(wa, wb)]
        ci = ci_of(diffs, seed=4000 + ep)
        pt = 100.0 * (c10 - c01) / args.N
        out.append(f"  ep{ep} vs ep120: {100.0*sum(wa)/args.N:.1f}% vs "
                   f"{100.0*sum(wb)/args.N:.1f}% 点差={pt:+.1f}pt "
                   f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                   f"2×2(AA={c11},AB={c10},BA={c01},BB={c00}) "
                   f"McNemar={m_p(c10, c01):.3e} "
                   f"| {'显著优于(CI下界>0)' if ci[0] > 0 else '否'}")
    text = "\n".join(out)
    with open(f'data_rl/p16_pair_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()
