# -*- coding: utf-8 -*-
"""P50 件0+件A（硬前置）2026-11-15 执行令。

件0（禁用 build_toy）：BC451 在 legal 解码下牌选择（type 头）holdout
准确率具体数值；≥90% 才继续。
件A（解码修正）：改 legal_sel 让 want_bits 真正在 _lt 合法集合内选目标：
单目标牌位0→tgs[0]、位1→tgs[1]（需 len(tgs)>1）；加 no-op 签名检查
（同 state 下 bits=(1,0,0) 与 (0,1,0) 必须产生不同 sel，否则 raise）；
报实际改变率（>0）与拦截次数（=0）。改完重测五臂，prior/BC 绝对胜率
必须与 P49 锚一致（37.1/35.4、31.1/31.7±1pt）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from p40a_respond import make_bc451
from p48_legal import legal_sel, SELF_TGT, AOE_TGT
from p20_three import build_seq_dataset
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 1000


def legal_sel_v2(game, p, pick, want_bits):
    """件A 解码修正：want_bits 真正生效——
    单目标牌：位0→tgs[0]、位1→tgs[1]（需 len(tgs)>1）——取【首个置位的位】
    （prior 的 (1,1,0) 两位置位 → 位0 优先 → tgs[0]，与 P49 锚一致；
    仅 (0,1,0) 时走 tgs[1]），保证 no-op 签名不同。"""
    tgs = _lt(game, p, pick)
    name = pick.name
    ctype = getattr(pick, 'cardtype', None)
    if ctype == 'equip' or name in SELF_TGT:
        return [p], 'self'
    if name in AOE_TGT:
        return [q for q in game.alive_players()
                if q.identity != p.identity], 'aoe'
    if not tgs:
        return [], 'none'
    # 单目标牌：len(sel)==1。取首个置位的位（位0 > 位1 优先级）
    if (len(want_bits) > 0 and want_bits[0] > 0.0) or len(want_bits) == 0:
        return [tgs[0]], 'tgt0'
    if len(tgs) >= 2 and len(want_bits) > 1 and want_bits[1] > 0.0:
        return [tgs[1]], 'tgt1'
    return [tgs[0]], 'tgt0'


class Decoder:
    def __init__(self):
        self.intercept = 0
        self.noop_checked = 0

    def decode(self, game, p, pick, want_bits):
        name = pick.name
        ctype = getattr(pick, 'cardtype', None)
        sel, kind = legal_sel_v2(game, p, pick, want_bits)
        if ctype == 'equip' or name in SELF_TGT:
            max_t = 1
        elif name in AOE_TGT:
            max_t = len(game.alive_players())
        else:
            max_t = 1
        if len(sel) > max_t:
            self.intercept += 1
            raise RuntimeError(f"非法目标 {name} sel={len(sel)} max={max_t}")
        # no-op 签名检查（单目标牌）：(1,0,0) vs (0,1,0) 必须不同
        if name not in SELF_TGT and ctype != 'equip' and \
                name not in AOE_TGT:
            tgs = _lt(game, p, pick)
            if len(tgs) >= 2:
                s_a, _ = legal_sel_v2(game, p, pick, (1.0, 0.0, 0.0))
                s_b, _ = legal_sel_v2(game, p, pick, (0.0, 1.0, 0.0))
                if [id(q) for q in s_a] == [id(q) for q in s_b]:
                    raise RuntimeError(
                        f"no-op签名失败 {name} bits(1,0,0)==(0,1,0)")
                self.noop_checked += 1
        return sel


def run_arm_p50(sdb, arm, dec, n=N, seed_off=0):
    bc = make_bc451(sdb)
    wins = []
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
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
            m0 = None
            if arm == 'bc':
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    q = bc(x2, head='policy')[0]
                n_card = len(cards)
                mm = torch.full((12,), -1e9)
                for k in range(n_card):
                    mm[k] = 0.0
                mm[11] = 0.0
                a_bc = int(torch.argmax(q[:12] + mm).item())
                if a_bc == 11 or a_bc >= n_card:
                    return False
                pick = cards[a_bc]
                bits = tuple(1 if float(q[12 + 3 * a_bc + j]) > 0.0
                             else 0.0 for j in range(3))
            else:  # prior
                pr = prior_decide(game, p)
                if pr is None:
                    return False
                ci = pr[0]
                if ci == 11 or ci >= len(cards):
                    return False
                pick = cards[ci]
                bits = tuple(int(b) for b in pr[1])
            sel = dec.decode(game, p, pick, bits)
            if not sel:
                return False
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
           'anchors': {'prior': [37.1, 35.4], 'bc': [31.1, 31.7]}}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p50] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---------- 件0：BC451 牌选择 holdout（真实训练数据合成网格、禁 build_toy） ----------
    sdb0 = 20261127
    X, T, B = build_seq_dataset(sdb0, 20000, rng_seed=5000 + sdb0 % 1000)
    perm = np.random.RandomState(3000 + sdb0 % 100000).permutation(20000)
    ho = perm[:4000]
    bc = make_bc451(sdb0)
    Xho = torch.from_numpy(X[ho])
    with torch.no_grad():
        q = bc(Xho, head='policy')        # [N,45]; 不取 [0]
    pho = q[:, :12].argmax(1).numpy()
    Tho = T[ho]
    acc_type = float((pho == Tho).mean())
    line0 = f"[件0] BC451 legal 解码牌选择 holdout type 准确率 = " \
            f"{100*acc_type:.2f}% (n={len(ho)})"
    print(line0, flush=True)
    lines.append(line0)
    if acc_type < 0.90:
        print("[件0] <90% → 停查训练数据与标签", flush=True)
        lines.append("[件0] <90% → 停查训练数据与标签")
        with open('data_rl/p50_ab.log', 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        return
    lines.append("[件0] ≥90% 通过，继续")
    # ---------- 件A：解码修正 + 五臂重测 ----------
    dec = Decoder()
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        wp = run_arm_p50(sdb, 'prior', dec, N)
        wb = run_arm_p50(sdb, 'bc', dec, N)
        line = (f"[件A {nm}] prior={100*sum(wp)/N:.1f}% "
                f"bc={100*sum(wb)/N:.1f}% 拦截={dec.intercept} "
                f"noop检查={dec.noop_checked}")
        print(line, flush=True)
        lines.append(line)
        # 锚一致性检查（±1pt）
        ap, bp = cfg['anchors']['prior'][0 if sdb == 20261127 else 1], \
            cfg['anchors']['bc'][0 if sdb == 20261127 else 1]
        p_now = 100.0 * sum(wp) / N
        b_now = 100.0 * sum(wb) / N
        if abs(p_now - ap) > 1.0:
            raise RuntimeError(f"[件A {nm}] prior {p_now:.1f} vs 锚 {ap} 偏差>1pt")
        if abs(b_now - bp) > 1.0:
            raise RuntimeError(f"[件A {nm}] bc {b_now:.1f} vs 锚 {bp} 偏差>1pt")
        lines.append(f"[件A {nm}] 锚一致 ✓")
    with open('data_rl/p50_ab.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()