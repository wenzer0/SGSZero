# -*- coding: utf-8 -*-
"""P17B 终评（2026-11-15 执行令判据 8：一级 = agent vs a 格原生 42.0/45.3%
逐局配对 CI 下界>0（超越，非追平）+ 2×2 + McNemar；主判据 = vs ε 配对差
CI 下界转正，ε 本运行内重采；诊断 = 残差使用率 / 相对先验 argmax 翻转率 /
先验覆盖率。零训练，复用已落盘 ckpt；异常显式抛出；同批逐局配对。」
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p16_mt_net import FullBCMT, PLAY_DIM
from p17b_residual import prior_decide, combine
from p7_eval import run_rule, run_eps, paired, mcnemar_p
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def run_p17b(ckpt, seed, stats):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = FullBCMT(60)
    net.load_state_dict(sd)
    net.eval()
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    local = {'resid': 0, 'dec': 0, 'flip': 0, 'prior_cov': 0, 'exc': 0}
    prev_prior = [0]

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        s = state60(game, p)
        prior = prior_decide(game, p)
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='play')[0]
        a_type, bits, used = combine(q, prior, len(cards), game, p)
        local['dec'] += 1
        local['resid'] += used
        if prior is not None and a_type != prior[0]:
            local['flip'] += 1
            local['prior_cov'] += 1
        elif prior is not None:
            local['prior_cov'] += 1
        else:
            local['flip'] += 1
        if a_type == 11 or a_type >= len(cards):
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception as e:
            local['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    stats['resid'] += local['resid']
    stats['dec'] += local['dec']
    stats['flip'] += local['flip']
    stats['prior_cov'] += local['prior_cov']
    stats['exc'] += local['exc']
    return int(g.winner == 'zhu'), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt_p17b', required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'ckpt_p17b': args.ckpt_p17b,
           'carrier_eval': '固定强对手(同批重采)',
           'judge1': 'vs a格原生 CI 下界>0 (超越非追平)',
           'judge_main': 'vs ε 配对差 CI 下界转正',
           'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    if args.dry_run:
        print(f"[p17b_eval] cfg={cfg_hash}")
        return
    st = {'resid': 0, 'dec': 0, 'flip': 0, 'prior_cov': 0, 'exc': 0}
    wa, wnat, wd = [], [], []
    eps_t = 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        a, st = run_p17b(args.ckpt_p17b, seed, st)
        wa.append(a)
        wnat.append(run_rule(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    p1 = paired(wa, wnat, seed=5656)
    p2 = paired(wa, wd, seed=5757)
    out = []
    out.append(f"[P17B 终评] seedbase={args.seedbase} N={args.N} cfg={cfg_hash}")
    out.append(f"  A=P17B {100.0*sum(wa)/args.N:.1f}% vs a格原生 "
               f"{100.0*sum(wnat)/args.N:.1f}% : 一级={p1['point']:+.1f}pt "
               f"CI[{p1['ci'][0]:+.1f},{p1['ci'][1]:+.1f}] "
               f"2×2(AA={p1['cnt'][0]},AB={p1['cnt'][1]},BA={p1['cnt'][2]},"
               f"BB={p1['cnt'][3]}) McNemar={p1['mcnemar']:.3e} "
               f"| 超越(CI下界>0)={'是' if p1['ci'][0] > 0 else '否'}")
    out.append(f"  A vs ε(主判据): {p2['point']:+.1f}pt "
               f"CI[{p2['ci'][0]:+.1f},{p2['ci'][1]:+.1f}] "
               f"2×2(AA={p2['cnt'][0]},AB={p2['cnt'][1]},BA={p2['cnt'][2]},"
               f"BB={p2['cnt'][3]}) McNemar={p2['mcnemar']:.3e} "
               f"| CI下界>0={'是' if p2['ci'][0] > 0 else '否'} "
               f"ε扰动={eps_t}")
    dc = max(1, st['dec'])
    out.append(f"  诊断: 残差使用率={100.0*st['resid']/dc:.1f}% "
               f"argmax翻转率={100.0*st['flip']/dc:.1f}% "
               f"先验覆盖率={100.0*st['prior_cov']/dc:.1f}% "
               f"决策数={st['dec']} 异常={st['exc']}")
    out.append(f"  run_id: seed{args.seed} seedbase={args.seedbase}")
    text = "\n".join(out)
    with open(f'data_rl/p17b_eval_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()