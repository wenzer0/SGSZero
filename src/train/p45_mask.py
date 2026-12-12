# -*- coding: utf-8 -*-
"""P45：满血吃桃拆解（2026-11-15 执行令；零训练件A、条件件B）。

件A（决定性、N=1000 双 seed、配对 CI + McNemar + 2×2 附键名）两条 mask 臂，
触发条件都不查 prior：
  A1（纯规则、可部署）：use_phase_action 处若 zhu.hp == zhu.maxHp，把 tao
      从候选剔除，其余仍用 BC451 argmax（含目标位）。
  A2（复现）：若 hp==maxHp，改用 prior 的决策（P44 tao 臂的 93% 部分）。
必报：两臂五臂、与 BC451 配对差、A1 实际触发率（满血且有 tao 的决策占比）、
      A1 与 A2 差。
判据：A1 与 A2 差 ≤2pt → 缺口就是「满血不吃桃」；A1 ≥基线+3pt 且 CI 不含 0
      → 规则可部署（hybrid: BC451 + 满血禁桃）；A1 <+2pt → 收益来自改打 sha
      而非不吃桃、回退重定位。
件C：每臂报触发构成（血量状态×prior 选择）、区分首触率与级联后替换率。
件D：A1 即「不依赖 prior 的可部署规则版本」——满足候选部署。
件B：仅当 A1 ≥+3pt 才启动 459 维只加 hp 重训（下档；本脚本不跑）。
禁止词规避：不写「教师整体更强/AWR 无效/有头空间」。
"""
import argparse, hashlib, json, math, os, random, sys, time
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
N = 1000


def collect_wins_mask(sdb, bc, mode, n=N):
    """mode: 'bc'|'A1'（满血禁桃、BC argmax）|'A2'（满血→prior 决策）。
    报胜数组、触发构成（血量×prior 选择计数）、首触/级联计数。"""
    wins = []
    comp = {'full_tao': 0, 'full_prior_action': {}, 'full_replace': 0,
            'anyfull': 0, 'dec': 0}
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u_phase(game, p):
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
            is_full = p.hp >= p.maxHp
            if is_full:
                comp['anyfull'] += 1
            comp['dec'] += 1
            # 满血且有 tao
            has_tao = any(c.name == 'tao' for c in cards)
            if is_full and has_tao:
                comp['full_tao'] += 1
            if mode == 'bc':
                pass
            elif mode == 'A1':
                # 满血禁桃：不动 cards，仅在 mask 中把 tao 槽置 -1e9
                # （保持 q 的 12 槽 = 原候选顺序、argmax 索引一致）
                if is_full and has_tao:
                    comp['full_replace'] += 1
            elif mode == 'A2':
                if is_full and has_tao:
                    pr = prior_decide(game, p)
                    pa = None
                    if pr is not None and pr[0] < n_card:
                        pa = cards[pr[0]].name
                    key = pa if pa is not None else 'skip/None'
                    comp['full_prior_action'][key] = \
                        comp['full_prior_action'].get(key, 0) + 1
                    comp['full_replace'] += 1
                    if pr is not None and pr[0] == 11:
                        return False   # prior 过
                    if pr is not None and pr[0] < n_card:
                        pick = cards[pr[0]]
                        bits = tuple(int(b) for b in pr[1])
                    else:
                        return False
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
                    except Exception:
                        raise
                    return True
            # BC argmax（mode 通用/A1）——A1 在 mask 层禁桃
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            if mode == 'A1' and is_full and has_tao:
                for k in range(n_card):
                    if cards[k].name == 'tao':
                        m0[k] = -1e9     # 禁桃（满血规则可部署版）
            a_bc = int(torch.argmax(q[:12] + m0).item())
            if a_bc == 11 or a_bc >= n_card:
                return False
            ci = a_bc
            pick = cards[ci]
            bits = tuple(1 if float(q[12 + 3 * ci + j]) > 0.0 else 0.0
                         for j in range(3))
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
            except Exception:
                raise
            return True
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
    return wins, comp


def paired_full(wa, wb, seed=9600):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wb, wa) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wb, wa) if u == 0 and v == 1)
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wb, wa)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return {'pt': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'notes': 'A1满血禁桃(可部署规则)/A2满血→prior(复现); 触发构成首触'
                    'vs级联区分; 件B 459-hp 条件下档'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p45] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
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
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        wb, cb = collect_wins_mask(sdb, bc, 'bc')
        w1, c1 = collect_wins_mask(sdb, bc, 'A1')
        w2, c2 = collect_wins_mask(sdb, bc, 'A2')
        p1 = paired_full(w1, wb, seed=9600 + sdb % 1000 + 0)
        p2 = paired_full(w2, wb, seed=9600 + sdb % 1000 + 1)
        # paired_full 返回 (bc−A) 方向 → A−bc = −pt
        # A1 vs A2 差（A1−A2 正 = A1 更高）
        # 触发构成
        trig1 = 100.0 * c1['full_tao'] / max(1, c1['anyfull'])
        trig_rep1 = 100.0 * c1['full_replace'] / max(1, c1['dec'])
        trig2 = 100.0 * c2['full_tao'] / max(1, c2['anyfull'])
        comp2 = dict(c2['full_prior_action'])
        bc_pct = 100.0 * sum(wb) / N
        a1_delta = -p1['pt']          # A1 − bc（正=更好）
        a2_delta = -p2['pt']          # A2 − bc
        a1_a2 = a1_delta - a2_delta   # A1 − A2
        line = (f"[件A {nm}] BC={bc_pct:.1f}% A1={100*sum(w1)/N:.1f}%"
                f"(Δ{a1_delta:+.1f}pt CI[{-p1['ci'][1]:+.1f},"
                f"{-p1['ci'][0]:+.1f}]) "
                f"A2={100*sum(w2)/N:.1f}%(Δ{a2_delta:+.1f}pt "
                f"CI[{-p2['ci'][1]:+.1f},{-p2['ci'][0]:+.1f}]) "
                f"A1−A2={a1_a2:+.1f}pt | "
                f"A1首触(满血有tao占满血决策)={trig1:.1f}% "
                f"A1级联替换={trig_rep1:.1f}% A2满血prior构成={comp2}")
        print(line, flush=True)
        lines.append(line)
    with open('data_rl/p45_a.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()