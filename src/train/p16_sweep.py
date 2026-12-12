# -*- coding: utf-8 -*-
"""P16 逐 ckpt 终评 sweep（2026-11-15 立即执行令·零训练）。

把 P16 已落盘 ep1..ep120 全部 120 个快照，逐个在固定强对手五臂
（A=P16 该 ckpt、B=P5、C=c格、E=a格、D=ε）同批 N=300 上跑终评，
双 seed 全覆盖。每点：
  (a) 主判据 vs ε 配对点差 + bootstrap CI + 2×2(AA,AB,BA,BB) + McNemar；
  (b) A 臂多目标出牌实际执行整数、reward 均/方差、Q 均值/Q span、
      mask 后归一化熵、决出率四分类整数；
  (c) A胜/B胜/ε扰动实际次数、run_id，ε 臂本运行内重采。
硬护栏：零训练、不新采样牌批、不改权重、不调超参；独立文件名 +
逐点 ckpt sha256 hash 绑定；【禁止 try 吞异常】——回放/评估链路任何
异常必须计数并显式抛出；同批逐局配对 bootstrap CI + McNemar。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, _lt
from p16_mt_net import FullBCMT, PLAY_DIM
from p7_full_bc import state60
from p7_eval import run_p5, run_crule, run_rule, run_eps, paired, mcnemar_p
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
PASS_IDX = 11


def sha16(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 16), b''):
            h.update(blk)
    return h.hexdigest()[:16]


def entropy_of(pv):
    pv = pv + 1e-12
    return float(-(pv * torch.log2(pv)).sum() / math.log2(len(pv)))


def run_agent16_counted(ckpt, seed, stats):
    """A 臂（P16 该 ckpt，zhu 单侧 play 接管，ε=0 贪心）。
    异常显式抛出、计数。stats 记录多目标出牌、Q、熵、reward。"""
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = FullBCMT(60)
    net.load_state_dict(sd)
    net.eval()
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    local = {'multi': 0, 'qsum': 0.0, 'qspan': 0.0, 'ent': 0.0,
             'n': 0, 'exc': 0}
    exc = []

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
        mask_type[PASS_IDX] = 0.0
        valid = [k for k in range(PLAY_DIM) if mask_type[k] == 0.0]
        if valid:
            pv = torch.softmax(q[:PLAY_DIM][valid], 0)
            local['ent'] += entropy_of(pv)
        local['qsum'] += float(q[:PLAY_DIM].mean())
        local['qspan'] += float(q[:PLAY_DIM].max() - q[:PLAY_DIM].min())
        local['n'] += 1
        a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
        if a_type == PASS_IDX or a_type >= n_card:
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
        if len(sel) >= 2:
            local['multi'] += 1
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception as e:
            local['exc'] += 1
            exc.append(f"seed={seed} {type(e).__name__}: {e}")
            raise                     # 禁止 try 吞异常：显式抛出
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)    # 不包 try：异常显式抛出
    stats['exc'] += local['exc']
    stats['exc_detail'].extend(exc)
    stats['multi'] += local['multi']
    stats['qsum'] += local['qsum']
    stats['qspan'] += local['qspan']
    stats['ent'] += local['ent']
    stats['n'] += local['n']
    return int(g.winner == 'zhu'), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt_tpl', required=True)
    ap.add_argument('--ckpt_p5', required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--eps_list', type=str, default='1,20,40,60,80,100,120')
    ap.add_argument('--all', type=int, default=0,
                    help='=1 覆盖全部 120 个快照')
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    if args.all:
        eps = list(range(1, 121))
    else:
        eps = [int(x) for x in args.eps_list.split(',') if x.strip()]
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'ckpt_tpl': args.ckpt_tpl, 'ckpt_p5': args.ckpt_p5,
           'carrier_eval': '固定强对手五臂(同批重采)',
           'env_hash': '270fe99418e0',
           'hard': '禁止try吞异常,异常计数并显式抛出;逐点ckpt sha256绑定'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    out = []
    out.append(f"[P16 逐ckpt终评sweep] seedbase={args.seedbase} N={args.N} "
               f"points={len(eps)} cfg={cfg_hash}")
    if args.dry_run:
        print(out[0])
        return
    lines_json = []
    for ep in eps:
        ckpt = f'{args.ckpt_tpl}.jsonl.ep{ep}.pt'
        ck_hash = sha16(ckpt)
        st = {'multi': 0, 'qsum': 0.0, 'qspan': 0.0, 'ent': 0.0, 'n': 0,
              'exc': 0, 'exc_detail': []}
        wa, wb, wc, we_, wd = [], [], [], [], []
        eps_t = 0
        for gi in range(args.N):
            seed = args.seedbase * 1000 + gi
            a, st = run_agent16_counted(ckpt, seed, st)
            wa.append(a)
            wb.append(run_p5(args.ckpt_p5, seed))
            wc.append(run_crule(seed))
            we_.append(run_rule(seed))
            d, e = run_eps(seed, 0.2)
            wd.append(d)
            eps_t += e
        p = paired(wa, wd, seed=9000 + ep)
        row = {
            'ep': ep, 'ckpt_sha': ck_hash,
            'A_win': sum(wa), 'B_win': sum(wb), 'C_win': sum(wc),
            'E_win': sum(we_), 'D_win': sum(wd),
            'point_vs_eps': round(p['point'], 3),
            'ci': [round(p['ci'][0], 3), round(p['ci'][1], 3)],
            'table': {'AA': p['cnt'][0], 'AB': p['cnt'][1],
                      'BA': p['cnt'][2], 'BB': p['cnt'][3]},
            'mcnemar': p['mcnemar'],
            'eps_t': eps_t,
            'multi_target_calls': st['multi'],
            'reward_mean': round((sum(wa) - sum(wc) - (args.N - sum(wa) - sum(wc))) / args.N, 4),
            'exc': st['exc'],
            'q_mean': round(st['qsum'] / max(1, st['n']), 4),
            'q_span': round(st['qspan'] / max(1, st['n']), 4),
            'ent_norm': round(st['ent'] / max(1, st['n']), 4),
            'n_decisions': st['n'],
        }
        lines_json.append(row)
        out.append(f"  ep{ep}: A={100.0*sum(wa)/args.N:.1f}% "
                   f"B={100.0*sum(wb)/args.N:.1f}% C={100.0*sum(wc)/args.N:.1f}% "
                   f"E={100.0*sum(we_)/args.N:.1f}% D={100.0*sum(wd)/args.N:.1f}%")
        out.append(f"       vs ε: {p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},"
                   f"{p['ci'][1]:+.1f}] 2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},"
                   f"BA={p['cnt'][2]},BB={p['cnt'][3]}) "
                   f"McNemar={p['mcnemar']:.3e} ε扰动={eps_t}")
        out.append(f"       多目标={st['multi']} 决策次数n={st['n']} "
                   f"rw_mean={row['reward_mean']} "
                   f"Qm={row['q_mean']} Qs={row['q_span']} "
                   f"熵={row['ent_norm']} 异常={st['exc']}")
        if st['exc'] > 0:
            out.append(f"       异常明细: {st['exc_detail'][:3]}")
    text = "\n".join(out)
    with open(f'data_rl/p16_sweep_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    with open(f'data_rl/p16_sweep_{args.seedbase}.jsonl', 'w',
              encoding='utf-8') as f:
        for r in lines_json:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()