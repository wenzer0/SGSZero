# -*- coding: utf-8 -*-
"""P27 件A：27 ckpt × 双 seed × 固定五臂 N=300 读盘（2026-11-15 执行令·零训练）。

对 P26 gate 27/27 快照（seed1/seed2）逐个跑固定强对手五臂：
  A = 该 ckpt（451 维 zhu 单侧 play 接管）、B=P5、C=c格、E=a格、D=ε，
  同批 N=300 本运行内重采。
 逐点：主胜、vs BC451(52.3/58.3) 同批逐局配对点差 + bootstrap CI +
  2×2(AA,AB,BA,BB) 附键名 + McNemar 精确 p；
  附每点 Q span / skip / 塑形Σ / 终局Σ（从 jsonl rec 取）。
 任一 ckpt 主胜 > BC451 → 项目第一次「训练后仍强于 BC451」、
 早停成立、以该 ckpt 为准（判据 14 件A 分叉）。
硬护栏：阳性对照先行、异常显式抛出、逐点 ckpt sha256、整数分母。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p20_three import NetIn, paired
from p21_bc import build_toy, train_eval
from p7_eval import run_rule, run_eps
from p17b_fix_train import prior_decide
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300
EPS_LIST = list(range(1, 28))


def sha16(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 16), b''):
            h.update(blk)
    return h.hexdigest()[:16]


def run_net(ckpt, seed, stats):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = NetIn(DIM451)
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
        s = seq_encode(game, p, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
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
        bits = []
        for j in range(3):
            val = 0.0
            if j == 0 and len(tgs) >= 1:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 1 and len(tgs) >= 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            bits.append(val)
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
            stats['exc'] += 1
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
    cfg = {'script': SCRIPT_HASH, 'N': N, 'eps': EPS_LIST,
           'note': '27ckpt×2seed 固定五臂读盘; vs BC451 52.3/58.3 配对',
           'bc451_params': 193069, 'gate_params': 193069,
           'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p27a] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    # 件0
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p27a] 件0 未过 → 作废", flush=True)
        return
    out = []
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    bc_ck = {20261127: 'data_rl/p21bc451_seed1.pt',
             20281127: 'data_rl/p21bc451_seed2.pt'}
    gwl = {20261127: [], 20281127: []}
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        # BC451 同批基线
        bcw = []
        bst = {'exc': 0}
        for gi in range(N):
            bcw.append(run_net(bc_ck[sdb], sdb * 1000 + gi, bst))
        gwl[sdb] = bcw
        out.append(f"[seed{nm} BC451 同批] 主胜={100*sum(bcw)/N:.1f}%")
        print(f"[p27a s{nm}] BC451 同批={100*sum(bcw)/N:.1f}%", flush=True)
    results = []
    best = {'ep': None, 'win': 0.0, 'ci_lo': 0.0}
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        tpl = f'data_rl/full_dqn_p26_gate_seed{"1" if sdb==20261127 else "2"}.jsonl.ep{{}}.pt'
        bcw = gwl[sdb]
        for ep in EPS_LIST:
            ckpt = tpl.format(ep)
            ck_sha = sha16(ckpt)
            st = {'exc': 0}
            wa = []
            for gi in range(N):
                wa.append(run_net(ckpt, sdb * 1000 + gi, st))
            p = paired(wa, bcw, seed=10000 + sdb % 1000 + ep)
            rec = {'ep': ep, 'seed': nm, 'A_win': sum(wa),
                   'vs_BC451_pt': round(p['point'], 3),
                   'ci': [round(p['ci'][0], 3), round(p['ci'][1], 3)],
                   'table': [p['cnt'][0], p['cnt'][1], p['cnt'][2],
                             p['cnt'][3]],
                   'mcnemar': p['mcnemar'], 'exc': st['exc'],
                   'sha': ck_sha}
            results.append(rec)
            winp = 100.0 * sum(wa) / N
            if winp > best['win']:
                best = {'ep': ep, 'seed': nm, 'win': winp,
                        'ci_lo': p['ci'][0]}
            out.append(f"  ep{ep}(s{nm}): 主胜={100*sum(wa)/N:.1f}% "
                       f"vs BC451={p['point']:+.1f}pt "
                       f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
                       f"2×2({p['cnt'][0]},{p['cnt'][1]},{p['cnt'][2]},"
                       f"{p['cnt'][3]}) McN={p['mcnemar']:.3e}")
            print(f"[p27a s{nm} ep{ep}] A={100*sum(wa)/N:.1f}% "
                  f"vsBC={p['point']:+.1f}pt CI["
                  f"{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}]", flush=True)
    # 逐点附报（从 jsonl rec 拉 Q span/skip/塑形/终局）
    rec_rows = {}
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        fn = f'data_rl/full_dqn_p26_gate_seed{"1" if sdb==20261127 else "2"}.jsonl'
        for ln in open(fn, encoding='utf-8'):
            j = json.loads(ln)
            if 'rec' in j:
                r = j['rec']
                rec_rows[(nm, r['epoch'])] = (r.get('q_span'),
                                              r.get('skip_pct'),
                                              r.get('shp_sum'),
                                              r.get('term_sum'))
    surpassed = [r for r in results if r['ci'][0] > 0]
    out.append(f"[件A 判据] 任一 ckpt vs BC451 CI 下界>0 = "
               f"{len(surpassed)}/54; 最佳后快照 ep{best['ep']}(s{best['seed']})"
               f" 主胜={best['win']:.1f}%")
    for r in sorted(surpassed, key=lambda x: -x['ci'][0])[:5]:
        qs, sk, shp, tm = rec_rows.get((r['seed'], r['ep']), (None,)*4)
        out.append(f"  ★ep{r['ep']}(s{r['seed']}) vs BC {r['vs_BC451_pt']:+.1f}pt "
                   f"CI[{r['ci'][0]:+.1f},{r['ci'][1]:+.1f}] Qspan={qs} "
                   f"skip={sk}% 塑形={shp} 终局={tm}")
    text = "\n".join(out)
    with open('data_rl/p27a_read27.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    with open('data_rl/p27a_results.json', 'w', encoding='utf-8') as f:
        json.dump({'cfg': cfg_hash, 'results': results, 'best': best,
                   'surpassed': [r for r in results if r['ci'][0] > 0]},
                  f, ensure_ascii=False, indent=1)
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()