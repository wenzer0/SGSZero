# -*- coding: utf-8 -*-
"""新路径首档 (b) 段：ep20–ep120 逐代 ckpt 在固定强对手五臂上的主胜配对差曲线。

载体 = 固定强对手五臂（与 P7/P11/P13εfix 终评同刻度，同批 N=300 本运行重采）：
  A=P13εfix 逐代 ckpt（zhu 单侧 play 接管）、B=P5、C=c格、E=a格、D=ε。
对 ep20/40/60/80/100/120 各跑一遍，得主胜 + 配对差 CI 曲线；
与 p14_samesource_arena 的同源对抗强度曲线并列对照，
量出固定尺对 agent 动作不敏感的程度。零训练、不改权重、不调超参。
config hash 跑前落盘；输出独立文件名。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from p14_samesource_arena import mcnemar_p, ci_of
from p13_epsfix_eval import run_agent13, run_p5, run_crule, run_rule, \
    run_eps, paired

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPS = [20, 40, 60, 80, 100, 120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    ckpt_tpl = f'data_rl/full_dqn_p13epsfix_seed{args.seed}'
    ckpt_p5 = f'data_rl/full_dqn_p5_seed{args.seed}.jsonl.ep120.pt'
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'ckpt_tpl': ckpt_tpl, 'ckpt_p5': ckpt_p5,
           'carrier_eval': '固定强对手五臂(同批重采)',
           'env_hash': '270fe99418e0',
           'note': '(b)段：逐代ckpt五臂主胜曲线 vs 同源对抗强度曲线对照'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    out = []
    out.append(f"[P13εfix 逐代五臂曲线(b)] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    if args.dry_run:
        print(out[0])
        return

    # (c) 段：A 臂 winner 数组 hash 绑定（P13εfix ep120 vs P11 ep120，
    #      同为五臂 A 臂、同批 N，winner hash + config hash 并列，闭合疑点 5）
    def winner_hash(ckpt):
        wins = []
        for gi in range(args.N):
            seed = args.seedbase * 1000 + gi
            wins.append(run_agent13(ckpt, seed))
        return wins, hashlib.sha256(
            json.dumps(wins, sort_keys=True).encode()).hexdigest()[:16]

    wa13, h13 = winner_hash(f'{ckpt_tpl}.jsonl.ep120.pt')
    wa11, h11 = winner_hash(
        f'data_rl/full_dqn_p11_seed{args.seed}.jsonl.ep120.pt')
    same = h13 == h11 and wa13 == wa11
    out.append(f"[绑定(c)] A臂 winner 数组 hash: P13εfix ep120 = {h13}, "
               f"P11 ep120 = {h11}; 逐位相同={same}; config hash={cfg_hash}")
    for ep in EPS:
        ckpt = f'{ckpt_tpl}.jsonl.ep{ep}.pt'
        wa, wb, wc, we_, wd = [], [], [], [], []
        eps_t = 0
        for gi in range(args.N):
            seed = args.seedbase * 1000 + gi
            wa.append(run_agent13(ckpt, seed))
            wb.append(run_p5(ckpt_p5, seed))
            wc.append(run_crule(seed))
            we_.append(run_rule(seed))
            d, e = run_eps(seed, 0.2)
            wd.append(d)
            eps_t += e
        row = [f"ep{ep}: A={100*sum(wa)/args.N:.1f}% "
               f"B={100*sum(wb)/args.N:.1f}% C={100*sum(wc)/args.N:.1f}% "
               f"E={100*sum(we_)/args.N:.1f}% D={100*sum(wd)/args.N:.1f}%"]
        for tag, w_ in (('vs B', wb), ('vs C', wc), ('vs E', we_),
                        ('vs D(ε主判据)', wd)):
            p = paired(wa, w_, seed=hash(f'{ep}{tag}') % 100000)
            row.append(f"  → {tag}: {p['point']:+.1f}pt "
                       f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
                       f"2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},"
                       f"BA={p['cnt'][2]},BB={p['cnt'][3]}) "
                       f"McNemar={p['mcnemar']:.3e}")
        row.append(f"  → ε扰动实际={eps_t}")
        out.append("\n".join(row))
    text = "\n".join(out)
    with open(f'data_rl/p14_curves_fivearms_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定(b)] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()