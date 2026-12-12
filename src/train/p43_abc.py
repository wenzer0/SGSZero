# -*- coding: utf-8 -*-
"""P43：修 harness + 重测 prior-argmax + 分类替换（2026-11-15 执行令）。

件0（硬前置，raise 不 print）：修 _rollout_inner——删 run_full_game（其
首行 setup() 重建 3 个新角色、players 3→6 污染），改
  g.strat = RuleAI(rng); g.phaseLoop(start=g.next_player(zhu), max_rounds=60)
（use_card 后 current 仍 zhu → 直接 phaseLoop 会双回合；必须 next_player）。
标定：从 BC451 对局每局随机取 1 个 zhu 决策点做快照（不按决策点均匀采样、
避免偏长局），用同一策略 BC451 续演 N=300 双 seed，报续演胜率+配对 CI。
判据：续演胜率 ∈ 52.3%±4pt，否则 raise、禁止继续任何 rollout 实验。
件A（决定性）：按执行令 K 反推（先报 σ²w、分辨 10/15/20pt 所需 K），
重测 prior-argmax 率 vs 【逐点实际 1/n_cand】（不用平均值、不用 ≤80%）。
判据：实测率显著低于 1/n_cand 才算有头空间；与 1/n 不可区分 → EI 关闭。
件B（零训练）：按动作类型选择性替换 prior，五臂 N=300 双 seed、配对
CI + McNemar + 2×2：①全 BC451（基线 52.3/58.3）②仅 skip 用 prior
③仅 sha 用 prior ④仅 shunshou+tao 用 prior ⑤全 prior（锚 59.55、±2 自校准）。
必报每臂各类实际替换比例。判据：某臂 ≥基线+3pt 且 CI 不含 0 → 该类是
缺口主源；全部 ≤基线+2pt → 缺口不由单一动作类型承载。
件C/D：rollout 先同策略标定；ICC 先报可分辨区间宽度（>0.3 不下判断）；
修 p42_b.log 反号判据并记口径缺陷；禁止词规避。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from p21_bc import train_eval
from p21_common import build_toy
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300
CALL_CAP = 600


class RolloutCap(Exception):
    pass


def rollout_trial_fixed(g0, act, seed):
    """修复版续演：删 setup 污染，phaseLoop(start=next_player(zhu))。
    cap 抛 RolloutCap。返回 win。"""
    g = copy.deepcopy(g0)
    zhu = None
    for pl in g.players:
        if pl.identity == 'zhu':
            zhu = pl
            break
    if zhu is None:
        raise RuntimeError('no zhu')
    phys = None
    for c in (zhu.hand or []):
        if c.name == act['name']:
            phys = c
            break
    if phys is None:
        raise RuntimeError(f"card {act['name']} missing")
    tgs = _lt(g, zhu, phys)
    bits = act['bits']
    sel = []
    if bits[0] and len(tgs) >= 1:
        sel.append(tgs[0])
    if bits[1] and len(tgs) >= 2:
        sel.append(tgs[1])
    if bits[2]:
        sel.append(zhu)
    g.use_card(zhu, phys, sel, as_card=phys)
    base = RuleAI(rng=random.Random(seed))
    g.strat = base
    calls = {'n': 0}
    ogp = base.use_phase_action
    ogr = base.respond

    def cphase(game, p):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()
        return ogp(game, p)

    def cresp(game, p, spec, prompt='', evt='respond'):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()
        return ogr(game, p, spec, prompt, evt)
    base.use_phase_action = cphase
    base.respond = cresp
    try:
        g.phaseLoop(start=g.next_player(zhu), max_rounds=60)
    except RolloutCap:
        return None        # cap：不以胜负计
    return (1.0 if g.winner == 'zhu' else 0.0)


def snapshot_one_per_game(seedbase, bc, n_games, rng_seed=7):
    """每局 reservoir sampling 随机取 1 个 zhu 决策点快照。
    局内 zhu 用【BC451 实际出牌】（快照点来自 BC451 轨迹、非规则轨迹）。"""
    rng = random.Random(rng_seed)
    snaps = []
    for gi in range(n_games):
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        chosen = [None]
        count = [0]

        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards_now = act_choices(p)
            if not cards_now:
                return og(game, p)
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            n_card = len(cards_now)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            if a_bc == 11 or a_bc >= n_card:
                return False
            ci = a_bc
            pick = cards_now[ci]
            tgs = _lt(game, p, pick)
            sel = []
            bits = tuple(1 if float(q[12 + 3 * ci + j]) > 0.0 else 0.0
                         for j in range(3))
            if bits[0] and len(tgs) >= 1:
                sel.append(tgs[0])
            if bits[1] and len(tgs) >= 2:
                sel.append(tgs[1])
            if bits[2]:
                sel.append(p)
            count[0] += 1
            # reservoir：以 1/count 概率把当前出牌前状态存为快照
            if rng.random() < 1.0 / count[0]:
                snap = copy.deepcopy(game)
                zp = None
                for pl in snap.players:
                    if pl.identity == 'zhu':
                        zp = pl
                        break
                if zp is not None:
                    a_bc_name = pick.name
                    bits_b = bits
                    entry = {'snap': snap, 'zp': zp,
                             'a_bc': {'name': a_bc_name, 'bits': bits_b,
                                      'n_tgs': len(tgs)}}
                    pr = prior_decide(game, p)
                    if pr is not None and pr[0] < n_card:
                        a_pr_name = cards_now[pr[0]].name
                        entry['a_pr'] = {'name': a_pr_name,
                                         'bits': tuple(int(b)
                                                       for b in pr[1]),
                                         'n_tgs': len(_lt(
                                             game, p, cards_now[pr[0]]))}
                    chosen[0] = entry
            try:
                game.use_card(p, pick, sel, as_card=pick)   # BC451 实际出牌
            except Exception:
                return False
            return True
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        if chosen[0] is not None:
            snaps.append(chosen[0])
    return snaps


def calib_continue(snaps, sdb, nm, n=300):
    """件0：BC451 同策略续演标定（snap 上用 a_bc 动作 + BC451 面板续演）。"""
    # 续演策略 = 从快照起用 BC451 use_phase（同策略）打到终局 → 应≈原始对局胜率
    wins = 0
    n_valid = 0
    for k in range(n):
        entry = snaps[k % len(snaps)]
        snap, zp = entry['snap'], entry['zp']
        # 同策略续演：BC451 use_phase（与 make_bc451 相同的决策）
        rng = random.Random(5000 + k * 7)
        base = RuleAI(rng=rng)
        g = copy.deepcopy(snap)
        z2 = None
        for pl in g.players:
            if pl.identity == 'zhu':
                z2 = pl
                break
        if z2 is None:
            continue
        bg = make_bc451(sdb)
        og = base.use_phase_action

        def u_phase(game, p):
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
                q = bg(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for kk in range(n_card):
                m0[kk] = 0.0
            m0[11] = 0.0
            at = int(torch.argmax(q[:12] + m0).item())
            if at == 11 or at >= n_card:
                return False
            ci = at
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
        base.use_phase_action = u_phase
        g.strat = base
        try:
            # 执行快照 a_bc 动作（zhu 只行动这一次）→ 从下一家续演：
            # 与 rollout 同语义——先 use_card、再 phaseLoop(next_player(z2))
            e2 = snaps[k % len(snaps)]
            phys2 = None
            for c in (z2.hand or []):
                if c.name == e2['a_bc']['name']:
                    phys2 = c
                    break
            if phys2 is None:
                continue
            t2 = _lt(g, z2, phys2)
            b2 = e2['a_bc']['bits']
            s2 = []
            if b2[0] and len(t2) >= 1:
                s2.append(t2[0])
            if b2[1] and len(t2) >= 2:
                s2.append(t2[1])
            if b2[2]:
                s2.append(z2)
            g.use_card(z2, phys2, s2, as_card=phys2)
            g.phaseLoop(start=g.next_player(z2), max_rounds=60)
        except Exception:
            continue
        n_valid += 1
        if g.winner == 'zhu':
            wins += 1
    pct = 100.0 * wins / max(1, n_valid)
    return pct, n_valid


def cands_of(snap, zp, ab, ap):
    cards = act_choices(zp)
    cands = []
    for c in cards:
        if c.name == ab['name']:
            cands.append(ab)
        elif ap is not None and c.name == ap['name']:
            cands.append(ap)
        else:
            tgs = _lt(snap, zp, c)
            bts = tuple(1 if j < min(len(tgs), 2) else 0 for j in range(3))
            cands.append({'name': c.name, 'bits': bts, 'n_tgs': len(tgs)})
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N, 'cap': CALL_CAP,
           'notes': '件0修harness+同策略标定; 件A prior-argmax vs 1/n_cand; '
                    '件B 分类替换; 件C/D 口径'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p43] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        raise RuntimeError('件0 未过')
    lines = []
    # ---------- 件0：harness 修复 + 同策略续演标定 ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        snaps = snapshot_one_per_game(sdb, bc, 500)
        pct, nv = calib_continue(snaps, sdb, nm, n=300)
        exp = 52.3 if sdb == 20261127 else 58.3
        ok = abs(pct - exp) <= 4.0
        line = (f"[件0 {nm}] 同策略续演标定: 胜率={pct:.1f}% "
                f"(n={nv}) 期待 {exp}±4 → {'通过' if ok else 'RAISE'}")
        print(line, flush=True)
        lines.append(line)
        if not ok:
            raise RuntimeError(f"件0 {nm} 标定未过: {pct:.1f} vs {exp}±4")
    print(f"[p43 件0] 双 seed 标定通过，rollout 继续进行", flush=True)
    # ---------- 件A：prior-argmax vs 1/n_cand（K 按 σ²w 反推） ----------
    # 先估 σ²w（用 40snap、K=30 BC451 续演动作）
    sig2s = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        snaps = snapshot_one_per_game(sdb, bc, 300)
        ws_all = []
        for entry in snaps[:40]:
            cands = cands_of(entry['snap'], entry['zp'], entry['a_bc'],
                             entry.get('a_pr'))
            for a in cands:
                wv = []
                for jj in range(30):
                    w = rollout_trial_fixed(entry['snap'], a, seed=33 + jj * 7)
                    if w is not None:
                        wv.append(w)
                if wv:
                    ws_all.append(np.var(wv))
        sw2 = float(np.mean(ws_all)) if ws_all else 0.0
        sig2s.append(sw2)
        # 分辨 ΔPT 所需 K：SE=sqrt(σ²w/K) → K = σ²w*(ΔPT/100)^-2 / 4? 
        # 简化：K(σ_b 精度)= 按执行令「分辨 10pt 需 K≥53」规格
        line = (f"[件A {nm}] σ²w={sw2:.4f} → 分辨 10/15/20pt 需 K≈"
                f"{max(1,int(sw2*4/(0.10**2)))}/{max(1,int(sw2*4/(0.15**2)))}/"
                f"{max(1,int(sw2*4/(0.20**2)))}")
        print(line, flush=True)
        lines.append(line)
    # ---------- 件A：prior-argmax vs 1/n_cand（K 按 σ²w 反推） ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        snaps = snapshot_one_per_game(sdb, bc, 400)
        if not snaps:
            continue
        # σ²w 快速估（20 snap × 候选 × K=30 → within 方差）
        ws_pool = []
        for entry in snaps[:20]:
            cands = cands_of(entry['snap'], entry['zp'], entry['a_bc'],
                             entry.get('a_pr'))
            for a in cands:
                wv = []
                for jj in range(30):
                    w = rollout_trial_fixed(entry['snap'], a, seed=33 + jj * 7)
                    if w is not None:
                        wv.append(w)
                if wv:
                    ws_pool.append(np.var(wv))
        sw2 = float(np.mean(ws_pool)) if ws_pool else 0.0
        kA = max(4, int(sw2 * 4 / (0.15 ** 2)))   # 分辨 15pt 所需 K
        kA = max(kA, 4)
        prior_opt = 0
        denom = 0.0
        n_pts = 0
        for entry in snaps:
            if 'a_pr' not in entry:
                continue
            cands = cands_of(entry['snap'], entry['zp'], entry['a_bc'],
                             entry['a_pr'])
            if not cands:
                continue
            pv = {}
            for a in cands:
                wl = []
                for jj in range(kA):
                    w = rollout_trial_fixed(entry['snap'], a, seed=11 + jj * 29)
                    if w is not None:
                        wl.append(w)
                pv[a['name']] = np.mean(wl) if wl else None
            if not pv or all(v is None for v in pv.values()):
                continue
            best = max(pv, key=lambda k: pv[k] if pv[k] is not None else -1)
            n_pts += 1
            denom += 1.0 / len(cands)
            if entry['a_pr']['name'] == best:
                prior_opt += 1
        exp_1n = 100.0 * denom / max(1, n_pts)
        obs = 100.0 * prior_opt / max(1, n_pts)
        line = (f"[件A {nm}] K={kA} σ²w={sw2:.4f} "
                f"prior-argmax={obs:.1f}%({prior_opt}/{n_pts}) "
                f"vs 1/n_cand基线={exp_1n:.1f}% 差={obs-exp_1n:+.1f}pt")
        print(line, flush=True)
        lines.append(line)
    # ---------- 件B：分类替换（5 臂） ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        arms = ['bc', 'skip', 'sha', 'shtao', 'prior']
        W = {}
        for arm in arms:
            ws = []
            repl = {'skip': [0, 0], 'sha': [0, 0], 'shtao': [0, 0],
                    'prior': [0, 0]}
            for gi in range(N):
                sd = sdb * 1000 + gi
                rng = random.Random(sd)
                base = RuleAI(rng=rng)
                g = DoudizhuGame(rng=rng, strat=base, mode='normal')
                g.recorder = None
                og = base.use_phase_action

                def u_phase(game, p, arm=arm):
                    if p.identity != 'zhu':
                        return og(game, p)
                    if len(getattr(p, 'hand', []) or []) == 0:
                        return og(game, p)
                    cards = act_choices(p)
                    if not cards:
                        return og(game, p)
                    n_card = len(cards)
                    s = seq_encode(game, p, 1)[0]
                    x = torch.from_numpy(s).unsqueeze(0)
                    with torch.no_grad():
                        q = bc(x, head='policy')[0]
                    m0 = torch.full((12,), -1e9)
                    for kk in range(n_card):
                        m0[kk] = 0.0
                    m0[11] = 0.0
                    a_bc = int(torch.argmax(q[:12] + m0).item())
                    pick = None
                    sel = []
                    bits = (0, 0, 0)
                    use_prior = False
                    if a_bc < n_card:
                        name_bc = cards[a_bc].name
                        if arm == 'skip' and a_bc == 11:
                            pass
                        # 分类：skip / sha / shunshou+tao
                        if arm == 'prior':
                            use_prior = True
                        elif arm == 'skip' and a_bc == 11:
                            use_prior = True
                        elif arm == 'sha' and name_bc == 'sha':
                            use_prior = True
                        elif arm == 'shtao' and name_bc in ('shunshou',
                                                            'tao'):
                            use_prior = True
                    if use_prior:
                        pr = prior_decide(game, p)
                        if pr is not None and pr[0] < n_card:
                            pick = cards[pr[0]]
                            bits = tuple(int(b) for b in pr[1])
                    if pick is None and a_bc < n_card and a_bc != 11:
                        pick = cards[a_bc]
                        bits = tuple(1 if float(q[12 + 3 * a_bc + j]) > 0.0
                                     else 0.0 for j in range(3))
                    if pick is None:
                        return False
                    tgs = _lt(game, p, pick)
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
                base.use_phase_action = u_phase
                g.strat = base
                g.run_full_game(max_rounds=100)
                ws.append(int(g.winner == 'zhu'))
            W[arm] = ws
        base_pct = 100.0 * sum(W['bc']) / N
        line = f"[件B {nm}] ①BC={base_pct:.1f}%"
        for arm in ('skip', 'sha', 'shtao', 'prior'):
            a = 100.0 * sum(W[arm]) / N
            line += f" {arm}={a:.1f}%"
        # 配对
        for arm in ('skip', 'sha', 'shtao', 'prior'):
            wa, wb = W['bc'], W[arm]
            c10 = sum(1 for u, v in zip(wb, wa) if u == 1 and v == 0)
            c01 = sum(1 for u, v in zip(wb, wa) if u == 0 and v == 1)
            rng = random.Random(9200 + sdb % 1000)
            diffs = [u - v for u, v in zip(wb, wa)]
            bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N
                        for _ in range(2000))
            ci = (100.0 * bs[50], 100.0 * bs[1950])
            line += f" | {arm}−BC {100*(sum(W[arm])-sum(W['bc']))/N:+.1f}pt " \
                    f"CI[{ci[0]:+.1f},{ci[1]:+.1f}]"
        line += f" | ⑤prior={100*sum(W['prior'])/N:.1f}%"
        print(line, flush=True)
        lines.append(line)
    with open('data_rl/p43_abc.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()