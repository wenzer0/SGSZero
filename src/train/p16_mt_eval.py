# -*- coding: utf-8 -*-
"""P16 终评（2026-11-15 执行令 8c）：固定强对手五臂，A=P16（新 45 槽 play 头）、
B=P5、C=c格、E=a格、D=ε，同批 N=300 本运行内重采。
主判据 = A vs D(ε) 配对差 CI 下界转正；ε 臂扰动实际次数上报。
A 臂载入 P16 终局 ckpt，zhu 单侧 play 接管（新空间决策 = 牌型 argmax + 目标位
sigmoid 独立选中）；其余接口规则。禁混自对弈载体读数入五臂。
config hash 跑前落盘；逐局配对 bootstrap CI + McNemar 精确。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, _lt
from p16_mt_net import FullBCMT, PLAY_DIM
from p7_eval import run_p5, run_crule, run_rule, run_eps, paired, mcnemar_p

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def run_agent16(ckpt, seed):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = FullBCMT(60)
    net.load_state_dict(sd)
    rng = random.Random(seed)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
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
        from p7_full_bc import state60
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
        # 目标位 sigmoid 独立选中（ε=0 贪心）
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
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception:
            pass
        return True
    base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt_p16', required=True)
    ap.add_argument('--ckpt_p5', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'ckpt_p16': args.ckpt_p16,
           'carrier_eval': '固定强对手五臂(同批重采)',
           'env_hash': '270fe99418e0',
           'note': 'A=P16新45槽play头 zhu单侧；主判据 vs ε CI 下界转正'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    wa, wb, wc, we_, wd, eps_t = [], [], [], [], [], 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        wa.append(run_agent16(args.ckpt_p16, seed))
        wb.append(run_p5(args.ckpt_p5, seed))
        wc.append(run_crule(seed))
        we_.append(run_rule(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    out = []
    out.append(f"[P16 终评·固定强对手五臂] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    out.append(f"  A=P16 {100*sum(wa)/args.N:.1f}% "
               f"B=P5重采 {100*sum(wb)/args.N:.1f}% "
               f"C=c格重采 {100*sum(wc)/args.N:.1f}% "
               f"E=a格重采 {100*sum(we_)/args.N:.1f}% "
               f"D=ε重采 {100*sum(wd)/args.N:.1f}%")
    for tag, w_ in (('A vs B(P5重采)', wb), ('A vs C(c格重采)', wc),
                    ('A vs E(a格重采)', we_), ('A vs D(ε重采·主判据)', wd)):
        p = paired(wa, w_, seed=hash(tag) % 100000)
        out.append(f"  {tag}: {p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},"
                   f"{p['ci'][1]:+.1f}] 2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},"
                   f"BA={p['cnt'][2]},BB={p['cnt'][3]}) "
                   f"McNemar={p['mcnemar']:.3e} "
                   f"| 主判据 CI 下界>0={'是' if p['ci'][0] > 0 else '否'}")
    out.append(f"  ε扰动实际={eps_t} A胜/B胜点差见上（本运行内重采）")
    out.append(f"  run_id: seed{args.seed} seedbase={args.seedbase}")
    text = "\n".join(out)
    with open(f'data_rl/p16_eval_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()