# -*- coding: utf-8 -*-
"""P42 件B：α 混合曲线（2026-11-15 执行令；决定性、零训练）。

use_phase_action 处按概率 α 用 prior 动作、1−α 用 BC451 动作（同一点
两动作都取【实际 bits】、不许 canonical 覆盖）。α∈{0,0.25,0.5,0.75,1.0}，
五臂 × 双 seed × N=300。
必报：五臂 vs α、真实口径教师一致率 vs α、每点实际采用 prior 动作的
实测比例（验证 α 生效）。
端点自校准（raise 不 print）：α=0 复现 52.3/58.3、α=1 复现 59.55（±2pt），
任一不满足直接抛异常。
判据：单调上升 → BC451 欠拟合、瓶颈是蒸馏不足、加大蒸馏/DAgger 才有意义；
      中间峰值 → BC451 部分偏离更好（P39 悖论解）；
      单调下降 → 「更贴教师更弱」、教师一致率不再是目标。
件C：教师一致率永久退役为改进目标、只作描述量双口径（合成/真实 17.9pt）。
件D：rollout 类实验报 cap/exception/全0/动作替换率；对照臂净位移 L2。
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
N = 300
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def run_alpha(sdb, bc, alpha, n=N, seed_off=0):
    """α 混合局：zhu use_phase 每点 α 概率 prior、1−α BC451（实际 bits）。"""
    pri_count = tot_count = 0
    wins = 0
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def use_phase(game, p):
            nonlocal pri_count, tot_count
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            n_card = len(cards)
            ab_c = ap_c = None
            bits_b = bits_p = None
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            if a_bc < n_card:
                ab_c = cards[a_bc]
                # BC 实际 tgt 位：从网络 q 读（12+3*ci+j），不许 canonical
                bits_b = tuple(
                    1 if float(q[12 + 3 * a_bc + j]) > 0.0 else 0.0
                    for j in range(3))
            pr = prior_decide(game, p)
            if pr is not None and pr[0] < n_card:
                ap_c = cards[pr[0]]
                bits_p = tuple(int(b) for b in pr[1])
            # 过（a_bc==11）为合法动作；其余非法（越界）→ False（对齐 P40A）
            if a_bc == 11:
                return False
            # 端点不消耗 rng（α=0 / α=1 与纯 BC / 纯 prior 单臂随机流一致，
            # 保证端点自校准可复现；α∈(0,1) 才掷）
            if alpha >= 1.0:
                use_pr = True
            elif alpha <= 0.0:
                use_pr = False
            else:
                use_pr = rng.random() < alpha
            if use_pr:
                # prior 语义：想过（ci==11 或越界）→ 过（False），
                # 不许 fallback 到 BC（否则 α=1 混入 BC 动作）
                if ap_c is None:
                    return False
                ci = pr[0]
                pick = ap_c
                bits = bits_p
            else:
                # BC 语义：a_bc==11 或越界已在上方 return False；此处 ab_c 必有效
                ci = a_bc
                pick = ab_c
                bits = bits_b
            tot_count += 1
            if use_pr:
                pri_count += 1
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
        base.use_phase_action = use_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
        if g.winner == 'zhu':
            wins += 1
    return (100.0 * wins / n, 100.0 * pri_count / max(1, tot_count))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N, 'alphas': ALPHAS,
           'judge': '单调升→欠拟合蒸馏不足; 峰→部分偏离更好; 单调降→贴师更弱',
           'calib': 'α=0复现52.3/58.3, α=1复现59.55(±2), 否则raise'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p42b] config hash={cfg_hash} dry_run={args.dry_run}",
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
        row = []
        for alpha in ALPHAS:
            a5, pri_ratio = run_alpha(sdb, bc, alpha)
            row.append({'alpha': alpha, 'A5': a5,
                        'prior_ratio': pri_ratio})
            print(f"[p42b {nm}] α={alpha} A5={a5:.1f}% "
                  f"prior实测={pri_ratio:.1f}%", flush=True)
        # 端点自校准
        a0 = row[0]['A5']
        exp0 = 52.3 if sdb == 20261127 else 58.3
        if abs(a0 - exp0) > 2.0:
            raise RuntimeError(f"α=0 端点自校准失败: A5={a0} (期待{exp0})")
        a1 = row[-1]['A5']
        if abs(a1 - 59.55) > 2.0:
            raise RuntimeError(f"α=1 端点自校准失败: A5={a1} (期待59.55)")
        print(f"[p42b {nm}] 端点自校准过: α0={a0:.1f}({exp0}) "
              f"α1={a1:.1f}(59.55)", flush=True)
        vals = [r['A5'] for r in row]
        inc = all(vals[i] <= vals[i+1] + 1e-9 for i in range(len(vals)-1))
        dec = all(vals[i] >= vals[i+1] - 1e-9 for i in range(len(vals)-1))
        peak = any(vals[i] > vals[i-1] and vals[i] > vals[i+1]
                   for i in range(1, len(vals)-1))
        if inc:
            verdict = '单调上升 → 蒸馏不足、加大蒸馏/DAgger'
        elif dec:
            verdict = '单调下降 → 更贴教师更弱、一致率非目标'
        elif peak:
            verdict = '中间峰值 → BC451 部分偏离更好（P39 悖论解）'
        else:
            verdict = f'非单调非峰（vals={vals}）→ 按读数裁定'
        lines.append(f"[p42b {nm}] α曲线 A5={[round(v,1) for v in vals]} "
                     f"→ {verdict}")
        print(lines[-1], flush=True)
    with open('data_rl/p42_b.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()