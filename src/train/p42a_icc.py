# -*- coding: utf-8 -*-
"""P42 件A：rollout 信噪比标定（2026-11-15 执行令；决定性、便宜、零训练）。

N=20 点（分歧 10 + 一致 10），每点每候选 K=30 次 rollout，续演 RuleAI
固定 seed 集合（候选间共享 seed → 配对有效）。
必报：σ²_within、σ²_between、ICC=σ²_b/(σ²_b+σ²_w)、cap 率、exception 计数、
全 0 丢弃率。
判据：ICC≥0.3 → rollout 有分辨力、K=3 严重不足，报「把 SE 压到 σ_b/2
所需的 K」；ICC≤0.05 → 无分辨力、EI 在本载体关闭；cap 率>5% → 先修
终局判据（提高 max_rounds 或改判）、禁止把 cap 当胜负。
硬护栏：except Exception 一律计数并 raise（不吞）；cap 单独计数、
cap 局不计入 ICC 计算但计入 cap 率。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
K = 30
NDIV = 10
NSAME = 10
CALL_CAP = 400


class RolloutCap(Exception):
    pass


def rollout_trial(g0, act, seed):
    """单次 rollout：深拷贝→执行候选→RuleAI 续演 60 轮→zhu 是否胜。
    cap 抛 RolloutCap；真异常计数后 raise（执行令硬护栏）。返回 (win, cap_flag)。"""
    g = copy.deepcopy(g0)
    zhu = None
    for pl in g.players:
        if pl.identity == 'zhu':
            zhu = pl
            break
    if zhu is None:
        raise RuntimeError('no zhu in snapshot')
    phys = None
    for c in (zhu.hand or []):
        if c.name == act['name']:
            phys = c
            break
    if phys is None:
        raise RuntimeError(f"card {act['name']} not in zhu hand")
    tgs = _lt(g, zhu, phys)
    bits = act['bits']
    sel = []
    if bits[0] and len(tgs) >= 1:
        sel.append(tgs[0])
    if bits[1] and len(tgs) >= 2:
        sel.append(tgs[1])
    if bits[2]:
        sel.append(zhu)
    g.use_card(zhu, phys, sel, as_card=phys)   # 异常不吞，上层计数并 raise
    base = RuleAI(rng=random.Random(seed))
    g.strat = base
    calls = {'n': 0}
    og_phase = base.use_phase_action
    og_resp = base.respond

    def capped_phase(game, p):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()
        return og_phase(game, p)

    def capped_resp(game, p, spec, prompt='', evt='respond'):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()
        return og_resp(game, p, spec, prompt, evt)
    base.use_phase_action = capped_phase
    base.respond = capped_resp
    try:
        g.run_full_game(max_rounds=60)
    except RolloutCap:
        return 0.0, True     # cap：不计胜负、计入 cap 率
    # 真异常（非 cap）冒泡 → 上层计数并 raise
    return (1.0 if g.winner == 'zhu' else 0.0), False


def cands_keep_bits(snap, zp, ab, ap):
    """候选 = 实际策略动作（ab/ap 各用自己 bits）+ 其余 canonical 占位。"""
    cards = act_choices(zp)
    idxb = {c.name: c for c in cards}
    cands = []
    for c in cards:
        if c.name == ab['name']:
            cands.append({'name': c.name, 'bits': ab['bits'],
                          'n_tgs': ab['n_tgs']})
        elif c.name == ap['name']:
            cands.append({'name': c.name, 'bits': ap['bits'],
                          'n_tgs': ap['n_tgs']})
        else:
            tgs = _lt(snap, zp, c)
            bts = tuple(1 if j < min(len(tgs), 2) else 0
                        for j in range(3))
            cands.append({'name': c.name, 'bits': bts, 'n_tgs': len(tgs)})
    return cands


def collect_points(seedbase, bc_net, n_div, n_same, games_cap=200):
    div, same = [], []
    for gi in range(games_cap):
        if len(div) >= n_div and len(same) >= n_same:
            break
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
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
                q = bc_net(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            ab_c = cards[a_bc] if a_bc < n_card else None
            pr = prior_decide(game, p)
            ap_c = cards[pr[0]] if (pr is not None and pr[0] < n_card) \
                else None
            if ab_c is None or ap_c is None:
                return og(game, p)
            # 各取实际 bits（BC 从网络 q 读 tgt 位、prior 用 pr[1]；非 canonical）
            bits_b = tuple(1 if float(q[12 + 3 * a_bc + j]) > 0.0 else 0.0
                           for j in range(3))
            bits_p = tuple(int(b) for b in pr[1])
            diff = ab_c.name != ap_c.name
            target = div if diff else same
            cap = n_div if diff else n_same
            if len(target) >= cap:
                return og(game, p)
            snap = copy.deepcopy(game)
            zp = None
            for pl in snap.players:
                if pl.identity == 'zhu':
                    zp = pl
                    break
            if zp is None:
                return og(game, p)
            entry = {'snap': snap, 'zp': zp,
                     'a_bc': {'name': ab_c.name, 'bits': bits_b,
                              'n_tgs': len(_lt(game, p, ab_c))},
                     'a_pr': {'name': ap_c.name, 'bits': tuple(int(x)
                                                               for x in
                                                               bits_p),
                              'n_tgs': len(_lt(game, p, ap_c))}}
            target.append(entry)
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
    return div, same


def icc_analyze(points, point_kind):
    """每点每候选 K=30 次 rollout → within/between 方差 + ICC。
    cap 局：计入 cap 率分母、不计入候选统计（不污染 within/between）。"""
    sigma_w2s, sigma_b2s, iccs = [], [], []
    caps = exc = 0
    total_trials = 0
    n_points_valid = n_zero_points = 0
    n_cands_total = 0
    for pt in points:
        cands = cands_keep_bits(pt['snap'], pt['zp'], pt['a_bc'], pt['a_pr'])
        cand_means = []
        cand_trials = []
        all_zero = True
        for a in cands:
            ws = []
            for jj in range(K):
                total_trials += 1
                try:
                    w, capf = rollout_trial(pt['snap'], a, seed=33 + jj * 7)
                except Exception as e:
                    exc += 1
                    raise
                if capf:
                    caps += 1
                    continue
                ws.append(w)
            if not ws:
                continue
            m = np.mean(ws)
            cand_means.append(m)
            cand_trials.append(ws)
            if max(ws) > 0.0:
                all_zero = False
        if all_zero or not cand_means:
            n_zero_points += 1
            continue
        n_points_valid += 1
        n_cands_total += len(cands)
        var_w = np.mean([np.var(np.array(ws)) for ws in cand_trials])
        var_b = np.var(np.array(cand_means))
        sigma_w2s.append(float(var_w))
        sigma_b2s.append(float(var_b))
        iccs.append(float(var_b / (var_b + var_w)) if (var_b + var_w) > 0
                    else 0.0)
    n_points_total = len(points)
    cap_rate = 100.0 * caps / max(1, total_trials)
    zero_rate = 100.0 * n_zero_points / max(1, n_points_total)
    sw = float(np.mean(sigma_w2s)) if sigma_w2s else 0.0
    sb = float(np.mean(sigma_b2s)) if sigma_b2s else 0.0
    icc = float(np.mean(iccs)) if iccs else 0.0
    return {'kind': point_kind, 'n_points': n_points_valid,
            'n_points_total': n_points_total, 'cap_rate': cap_rate,
            'exception': exc, 'zero_rate': zero_rate,
            'sigma_w2': sw, 'sigma_b2': sb, 'ICC': icc,
            'avg_cands': n_cands_total / max(1, n_points_valid),
            'K': K}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'K': K, 'NDIV': NDIV, 'NSAME': NSAME,
           'cap': CALL_CAP,
           'judge': 'ICC≥0.3有分辨力(报SE到σ_b/2所需K); ≤0.05无分辨力EI关; '
                    'cap>5%先修终局判据'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p42a] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    lines = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        div, same = collect_points(sdb, bc, NDIV, NSAME)
        res = []
        for pts, kind in ((div, 'div'), (same, 'same')):
            if not pts:
                continue
            r = icc_analyze(pts, kind)
            res.append(r)
            # SE→σ_b/2 所需 K：σ_w²/K 降至 σ_b²/4 → K = 4σ_w²/σ_b²
            if r['ICC'] >= 0.3 and r['sigma_b2'] > 0:
                k_need = max(1, int(4 * r['sigma_w2'] /
                                    max(1e-9, r['sigma_b2'])))
                ktxt = f" SE到σ_b/2需K≈{k_need}"
            else:
                ktxt = ""
            line = (f"[p42a:{nm} {kind}] n={r['n_points']}/"
                    f"{r['n_points_total']} ICC={r['ICC']:.3f} "
                    f"σ²w={r['sigma_w2']:.4f} σ²b={r['sigma_b2']:.4f} "
                    f"cap率={r['cap_rate']:.1f}% "
                    f"exception={r['exception']} 全0丢弃={r['zero_rate']:.0f}%"
                    f" 均候选={r['avg_cands']:.2f}{ktxt}")
            print(line, flush=True)
            lines.append(line)
    with open('data_rl/p42_a.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()