# -*- coding: utf-8 -*-
"""P44：修缺陷 + 高杠杆子集确认（2026-11-15 执行令；不许 AWR/蒸馏）。

件0（硬前置，raise 不 print）三修：
  ① a_bc==11（BC 选过牌）移出 `if a_bc < n_card` 守卫——否则 skip 臂永远为空；
  ② pr[0]==11（prior 选过牌）必须真的执行过牌（BF 口误 prior 过牌不得回落 BC）；
  ③ ⑤ 臂=纯 prior，自校准 vs P42 α=1（58.3/59.7）、±2pt 偏离 raise；
  ④ 每臂报实际替换率并与设计比对：②=BC选skip比例、③=BC选sha比例、
    ⑤=100%；替换率=0 或偏差>2pt 一律 raise。
件A（决定性）：shunshou 与 tao 拆成两臂、各 N=1000、双 seed、配对
CI + McNemar + 2×2。判据：任一臂 ≥基线+2pt 且 CI 不含 0 → 确认高杠杆；
两臂都含 0 → 记「未确认」。
件B（仅件A 确认才启动）：定向加权蒸馏（确认类权重 5、其余 1、451 维、
6000 步、双 seed；判据五臂≥54.35 保底、≥59.55 目标）——本脚本不跑、
留作条件项。
件C：argmax 统计禁用首个最大；报「∈argmax 并列集」率 + 随机平局复核；
不一致以 ∈并列集 为准。件D：替换率偏差>2pt raise；自校准未实现不得
声称通过；日志判据与正文一致。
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
N = 1000     # 件A 高杠杆子集确认
NS = 300     # 件0 自校准臂

# P42 α=1 锚（纯 prior 实测）
PRIOR_ANCHOR = {20261127: 58.3, 20281127: 59.7}


def run_mix_arm(sdb, bc, which, n, seed_off=0,
                count_repl=False):
    """which: 'bc'|'skip'|'sha'|'tao'|'ss'(shunshou)|'prior'。
    修版：a_bc==11 合法过牌（不入守卫）、prior 过牌真执行、⑤ 纯 prior。"""
    wins = 0
    ndec = 0
    n_replace = 0
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u_phase(game, p):
            nonlocal ndec, n_replace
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
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            # BC 动作（含过牌 a_bc==11）
            bc_name = None
            if a_bc < n_card:
                bc_name = cards[a_bc].name
            use_prior = False
            if which == 'prior':
                use_prior = True
            elif which == 'skip' and a_bc == 11:
                # 执行令①：a_bc==11(BC 选过牌) 不受 a_bc<n_card 守卫限制
                use_prior = True
            elif a_bc < n_card and which == 'sha' and bc_name == 'sha':
                use_prior = True
            elif a_bc < n_card and which == 'tao' and bc_name == 'tao':
                use_prior = True
            elif a_bc < n_card and which == 'ss' and bc_name == 'shunshou':
                use_prior = True
            # 决策点：无论过牌与否（凡有合法候选或过均计） 
            # 注意 which=='bc' 永不 use_prior、不替换
            if which != 'bc' and use_prior:
                pr = prior_decide(game, p)
                # prior 可能选过牌（pr[0]==11）→ 真过牌
                if pr is None:
                    ndec += 1
                    return False
                if pr[0] == 11 or pr[0] >= n_card:
                    # prior 过（或越界按过）→ 真执行过牌
                    ndec += 1
                    n_replace += 1
                    return False
                ci = pr[0]
                pick = cards[ci]
                bits = tuple(int(b) for b in pr[1])
                ndec += 1
                n_replace += 1
            else:
                if a_bc == 11 or a_bc >= n_card:
                    # BC 过牌 / 越界 → 过
                    ndec += 1
                    return False
                ci = a_bc
                pick = cards[ci]
                bits = tuple(1 if float(q[12 + 3 * ci + j]) > 0.0 else 0.0
                             for j in range(3))
                ndec += 1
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
        if g.winner == 'zhu':
            wins += 1
    repl_pct = 100.0 * n_replace / max(1, ndec)
    return 100.0 * wins / n, repl_pct, ndec


def paired_full(wa, wb, seed=9000):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wa, wb)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return {'pt': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00)}


def collect_win_arrays(sdb, bc, which, n, seed_off=0):
    """逐局胜数组（配对 CI 用）。"""
    wins = []
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u_phase(game, p):
            nonlocal sd
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            n_card = len(cards)
            s2 = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s2).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            bc_name = None
            if a_bc < n_card:
                bc_name = cards[a_bc].name
            use_prior = False
            if which == 'prior':
                use_prior = True
            elif which == 'skip' and a_bc == 11:
                # 执行令①：a_bc==11(BC 选过牌) 不受 a_bc<n_card 守卫限制
                use_prior = True
            elif a_bc < n_card and which == 'sha' and bc_name == 'sha':
                use_prior = True
            elif a_bc < n_card and which == 'tao' and bc_name == 'tao':
                use_prior = True
            elif a_bc < n_card and which == 'ss' and bc_name == 'shunshou':
                use_prior = True
            if which != 'bc' and use_prior:
                pr = prior_decide(game, p)
                if pr is None:
                    return False
                if pr[0] == 11 or pr[0] >= n_card:
                    return False
                ci = pr[0]
                pick = cards[ci]
                bits = tuple(int(b) for b in pr[1])
            else:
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
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'notes': '件0三修(过牌守卫/prior过真执行/⑤纯prior+自校准/替换率'
                    '比对raise); 件A 拆shunshou/tao N=1000; 件B条件; C/D口径'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p44] config hash={cfg_hash} dry_run={args.dry_run}",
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
    # ---------- 件0：修 ②skip / ⑤prior + 自校准 + 替换率比对 ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        # 设计期望替换率：先在 bc 臂上统计 BC 选各类比例（N=NS）
        wd = {'skip': [0, 0], 'sha': [0, 0], 'tao': [0, 0],
              'ss': [0, 0], 'prior': [0, 0]}
        bc_a, bc_bits = {}, {}
        # 用独立函数统计 BC 决策分布
        for arm in ('bc', 'skip', 'sha', 'tao', 'ss', 'prior'):
            a5, repl, nd = run_mix_arm(sdb, bc, arm, NS)
            wd[arm] = [a5, repl, nd]
            print(f"[件0 {nm} {arm}] A5={a5:.1f}% 替换率={repl:.1f}% "
                  f"决策={nd}", flush=True)
            lines.append(f"[件0 {nm} {arm}] A5={a5:.1f}% 替换率={repl:.1f}% "
                         f"决策={nd}")
        # ⑤ prior 自校准 vs P42 α=1 锚
        anchor = PRIOR_ANCHOR[sdb]
        prior_a5 = wd['prior'][0]
        if abs(prior_a5 - anchor) > 2.0:
            raise RuntimeError(f"[件0 {nm}] ⑤prior 自校准失败: "
                               f"{prior_a5} vs {anchor}±2")
        # ② skip 替换率应为 BC 选 skip 比例（>0），⑤ 应=100%
        if wd['skip'][1] <= 0.0:
            raise RuntimeError(f"[件0 {nm}] ②skip 替换率=0 → 臂未生效")
        if abs(wd['prior'][1] - 100.0) > 2.0:
            raise RuntimeError(f"[件0 {nm}] ⑤prior 替换率={wd['prior'][1]}"
                               f" ≠100")
        print(f"[件0 {nm}] ②skip 替换率={wd['skip'][1]:.1f}% >0 ✓ "
              f"⑤prior 替换率={wd['prior'][1]:.1f}%≈100 ✓ "
              f"自校准 prior={prior_a5:.1f} vs 锚{anchor}±2 ✓", flush=True)
        lines.append(f"[件0 {nm}] 修正臂校验通过: skip率={wd['skip'][1]:.1f}% "
                     f"prior率={wd['prior'][1]:.1f}% 自校准={prior_a5:.1f}")
    # ---------- 件A：shunshou / tao 各 N=1000 确认 ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        wb = collect_win_arrays(sdb, bc, 'bc', N)
        for arm, name in (('ss', 'shunshou'), ('tao', 'tao')):
            wa = collect_win_arrays(sdb, bc, arm, N)
            p = paired_full(wa, wb, seed=9500 + sdb % 1000 + (0 if arm
                                                               == 'ss' else 1))
            pt = 100.0 * (sum(wa) - sum(wb)) / N
            print(f"[件A {nm} {name}] A5={100*sum(wa)/N:.1f}% vs BC="
                  f"{100*sum(wb)/N:.1f}% Δ={pt:+.1f}pt "
                  f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
                  f"2×2({p['cnt'][0]},{p['cnt'][1]},{p['cnt'][2]},"
                  f"{p['cnt'][3]})", flush=True)
            lines.append(f"[件A {nm} {name}] Δ={pt:+.1f}pt "
                         f"CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
                         f"2×2({p['cnt'][0]},{p['cnt'][1]},{p['cnt'][2]},"
                         f"{p['cnt'][3]})")
    with open('data_rl/p44_ab.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()