# -*- coding: utf-8 -*-
"""P43 复核（只读）：两处实现缺陷 + 一处平局偏置
(1) 件B ②skip 臂是否可达：代码里 `if a_bc < n_card:` 包住了 `arm=='skip' and a_bc==11`，
    n_card<=11 → a_bc==11 永远进不去 → ② 从未生效（CI[0,0] 的机制）。
(2) 件B ⑤prior 是否真是纯 prior：`if pr[0] < n_card` 把 prior 的 skip（ci==11）排除，
    静默回落 BC → ⑤ 实为「非 skip 用 prior、skip 用 BC」。
(3) 件A 的 argmax 平局：`max(pv, key=...)` 取 dict 首个最大 → 平局由手牌顺序裁决，
    与策略优劣无关。分解「prior 在 argmax 并列集内」与「并列集内首个」。
"""
import sys, os, copy, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p43_abc import rollout_trial_fixed, cands_of, snapshot_one_per_game
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

OUT = []


def log(s):
    print(s, flush=True)
    OUT.append(s)


def bc_idx(bc, g, p, cards):
    n = len(cards)
    s = seq_encode(g, p, 1)[0]
    x = torch.from_numpy(s).unsqueeze(0)
    with torch.no_grad():
        q = bc(x, head='policy')[0]
    m0 = torch.full((12,), -1e9)
    for k in range(n):
        m0[k] = 0.0
    m0[11] = 0.0
    return int(torch.argmax(q[:12] + m0).item())


def arm_count(seedbase, bc, ngames=40):
    """统计每臂：决策数 / use_prior 命中 / 真被替换 / prior说skip而回落。"""
    st = {a: dict(n=0, hit=0, repl=0, fallback_skip=0) for a in
          ('prior', 'skip', 'sha', 'shtao')}
    ndec = 0
    for gi in range(ngames):
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        def u_phase(game, p):
            nonlocal ndec
            if p.identity != 'zhu' or len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            n_card = len(cards)
            a_bc = bc_idx(bc, game, p, cards)
            ndec += 1
            name_bc = cards[a_bc].name if a_bc < n_card else None
            for arm in st:
                d = st[arm]
                d['n'] += 1
                use_prior = False
                if a_bc < n_card:                      # ← 与 P43 同构的守卫
                    if arm == 'prior':
                        use_prior = True
                    elif arm == 'skip' and a_bc == 11:
                        use_prior = True
                    elif arm == 'sha' and name_bc == 'sha':
                        use_prior = True
                    elif arm == 'shtao' and name_bc in ('shunshou', 'tao'):
                        use_prior = True
                if use_prior:
                    d['hit'] += 1
                    pr = prior_decide(game, p)
                    if pr is not None and pr[0] < n_card:
                        d['repl'] += 1
                    elif pr is not None and pr[0] == 11:
                        d['fallback_skip'] += 1
            # 实际执行 BC 动作（保持轨迹为 BC451）
            if a_bc < n_card:
                pick = cards[a_bc]
                tgs = _lt(game, p, pick)
                sel = []
                if len(tgs) >= 1:
                    sel.append(tgs[0])
                if len(tgs) >= 2:
                    sel.append(tgs[1])
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception:
                    return og(game, p)
                return True
            return False
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
    log(f"[件B 生效计数] 决策点 {ndec}（{ngames} 局）")
    for arm, d in st.items():
        log(f"   {arm:6s}: use_prior命中={d['hit']}({100.0*d['hit']/max(1,d['n']):.1f}%) "
            f"真替换={d['repl']}({100.0*d['repl']/max(1,d['n']):.1f}%) "
            f"prior说skip→回落BC={d['fallback_skip']}({100.0*d['fallback_skip']/max(1,d['n']):.1f}%)")
    return st


def tie_break(sdb, nm, bc, npts=60, K=4):
    snaps = snapshot_one_per_game(sdb, bc, npts)
    obs = 0; in_tie = 0; exp_in = 0.0; first_of_tie = 0
    n = 0
    pos = []
    for e in snaps:
        if 'a_pr' not in e:
            continue
        cands = cands_of(e['snap'], e['zp'], e['a_bc'], e['a_pr'])
        if not cands:
            continue
        pv = {}
        for a in cands:
            wl = [rollout_trial_fixed(e['snap'], a, seed=11 + j * 29) for j in range(K)]
            wl = [w for w in wl if w is not None]
            pv[a['name']] = float(np.mean(wl)) if wl else None
        if not pv or all(v is None for v in pv.values()):
            continue
        n += 1
        mx = max(v for v in pv.values() if v is not None)
        tie = [k for k, v in pv.items() if v == mx]
        best = max(pv, key=lambda k: pv[k] if pv[k] is not None else -1)
        nm_pr = e['a_pr']['name']
        names = [c['name'] for c in cands]
        pos.append(names.index(nm_pr) / max(1, len(names) - 1))
        exp_in += len(tie) / len(names)
        if nm_pr in tie:
            in_tie += 1
        if nm_pr == best:
            obs += 1
            if len(tie) > 1:
                first_of_tie += 1
    log(f"[件A {nm}] n={n} K={K}")
    log(f"   实测 prior=argmax: {obs}/{n} = {100.0*obs/max(1,n):.1f}%")
    log(f"   prior 在 argmax 并列集内: {in_tie}/{n} = {100.0*in_tie/max(1,n):.1f}% "
        f"| 纯噪声期望 {100.0*exp_in/max(1,n):.1f}%")
    if in_tie:
        log(f"   并列集内被首个取中: {first_of_tie}/{in_tie} = "
            f"{100.0*first_of_tie/in_tie:.1f}%")
    log(f"   prior 动作在候选表中的相对位置: 均值 {np.mean(pos):.2f}（0=首位,1=末位）")


def main():
    bc = make_bc451(20261127)
    arm_count(20261127, bc, 40)
    tie_break(20261127, 's1', bc, 60, 4)
    with open('data_rl/p43x_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()
