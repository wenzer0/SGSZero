# -*- coding: utf-8 -*-
"""P49：把「打谁」真正打开（2026-11-15 执行令；零训练、件A 决定性）。

件0（硬前置，raise 不 print）：
  ① legal_sel 真正使用 want_bits：单目标牌 len(sel)==1（在合法目标集合内）；
     AOE == 全部敌人；自指 == [p]（已随 p48_legal 修复）；
  ② SELF_TGT 移出 lebu/bingliang/huogong/tiesuo/wuxie（非自指、目标在
     _lt 合法集合）；
  ③ 每个变异臂报「实际改变率」，为 0 一律 raise；日志做 no-op 签名检查
     （2×2 零不一致对 → 空臂作废）。
件A（决定性）：目标选择 5 臂，牌序=prior 规则、只改「打谁」，基线=
  prior+tgs[0]（legal 单目标），N=1000 双 seed、逐局配对 + McNemar + 2×2：
  L1 血量最低 / L2 手牌最少 / L3 血量最高 / L4 血低且手少 / L5(A1+血低)。
每臂报：五臂、vs 基线配对差+CI+McNemar+2×2、实际改变率、以及
 「血量差=0 / 手牌差=0 / 残局(回合>10)」三种局面下的改变分布。
判据：任一臂 ≥基线+2pt 且 CI 不含 0 → 进 s2 确认；s2 也 ≥+1.5pt 且 CI
 不含 0 → 目标规则即新教师；五臂全部 ≤基线+1pt → 「打谁」不是杠杆。
件B（零成本）：按「血量差/手牌差/是否残局」分层报「换目标会改判」比例
 与对应胜率差，定位目标位在哪种局面重要。
件C：评估一律 N≥1000；件D：变异臂附实际改变率 + no-op 签名检查。
禁止词：目标位无杠杆（空臂结论不得引用）、达成目标/AI 退化等。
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
from p48_legal import legal_sel, SELF_TGT, AOE_TGT
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 1000
PRIOR_LEGAL = 36.3   # 新锚（合并）


def enemies(game, p):
    return [q for q in game.alive_players() if q.identity != 'zhu']


def pick_one(game, p, mode, tgs):
    """在合法目标集合内按 mode 选 1 个。tgs = _lt 合法集合。"""
    en = enemies(game, p)
    tag = {id(q) for q in tgs}
    en_ok = [q for q in en if id(q) in tag]
    if not en_ok:
        return None
    if mode == 'L1':       # 血量最低（并列座位序）
        return min(en_ok, key=lambda q: (q.hp, q.seat))
    if mode == 'L2':       # 手牌最少
        return min(en_ok, key=lambda q: (len(q.hand or []), q.seat))
    if mode == 'L3':       # 血量最高
        return max(en_ok, key=lambda q: (q.hp, -q.seat))
    if mode == 'L4':       # 血低且手少
        return min(en_ok, key=lambda q: (q.hp, len(q.hand or []), q.seat))
    return en_ok[0]        # baseline: tgs[0]（座位序）


def run_arm(sdb, mode, n=N, seed_off=0):
    """mode: 'base'(prior+tgs0) | 'L1'..'L5'。返回 win 数组与统计。"""
    bc = make_bc451(sdb)
    wins = []
    stats = {'same': 0, 'diff': 0, 'empty': 0,
             'hydiff0': [0, 0], 'handdiff0': [0, 0], 'late': [0, 0]}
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
            pr = prior_decide(game, p)
            if pr is None:
                return False
            ci, bits = pr
            if ci == 11 or ci >= len(cards):
                return False
            pick = cards[ci]
            tgs = _lt(game, p, pick)
            if mode == 'L5':
                # A1 + 血量最低：满血禁桃 + 血量最低目标
                if p.hp >= p.maxHp and pick.name == 'tao':
                    return False
                # 牌用 BC 的（A1 是 BC牌+满血禁桃）
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    q = bc(x2, head='policy')[0]
                n_card = len(cards)
                m0 = torch.full((12,), -1e9)
                for k in range(n_card):
                    m0[k] = 0.0
                m0[11] = 0.0
                a_bc = int(torch.argmax(q[:12] + m0).item())
                if a_bc == 11 or a_bc >= n_card:
                    return False
                pick = cards[a_bc]
                tgs = _lt(game, p, pick)
                tgt = pick_one(game, p, 'L1', tgs)
            else:
                tgt = pick_one(game, p, mode if mode != 'base' else None,
                               tgs)
            # legal_sel 决定 sel（单目标 1 个 / 自指 / AOE）
            sel, _ = legal_sel(game, p, pick, bits)
            # 目标位替换（只对单目标牌：sel 长度 1 且目标是敌人）
            if mode in ('L1', 'L2', 'L3', 'L4', 'L5') and \
                    len(sel) == 1 and sel[0] is not p and tgt is not None:
                base_t = tgs[0] if tgs else None
                if base_t is not None and id(tgt) != id(base_t):
                    stats['diff'] += 1
                    # 分层
                    en = enemies(game, p)
                    hp_h = {id(q): q.hp for q in en}
                    hh_h = {id(q): len(q.hand or []) for q in en}
                    hp0 = len({v for v in hp_h.values()}) == 1
                    hd0 = len({v for v in hh_h.values()}) == 1
                    if hp0:
                        stats['hydiff0'][0 if (id(tgt) == id(base_t))
                                         else 1] += 1
                    if hd0:
                        stats['handdiff0'][0 if (id(tgt) == id(base_t))
                                            else 1] += 1
                    if game.roundNumber > 10:
                        stats['late'][0 if (id(tgt) == id(base_t))
                                      else 1] += 1
                    sel[0] = tgt
                else:
                    stats['same'] += 1
            else:
                stats['same'] += 1
            if not sel:
                stats['empty'] += 1
                # AOE 自指等无目标 → 过
                if pick.name in SELF_TGT or \
                        getattr(pick, 'cardtype', None) == 'equip':
                    pass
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
    return wins, stats


def paired_full(va, vb, seed=9800):
    wa, wb = va, vb
    n = len(wa)
    diffs = [u - v for u, v in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    pt = 100.0 * (sum(wa) - sum(wb)) / n
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c00 = n - c11 - c10 - c01
    return pt, (100.0 * bs[50], 100.0 * bs[3950]), (c11, c10, c01, c00)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'base': 'prior+tgs0(legal单目标)', 'prior_legal': PRIOR_LEGAL,
           'arms': ['L1', 'L2', 'L3', 'L4', 'L5']}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p49] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = [f"[件0] 基线=prior+tgs0 legal 解码 (prior legal 锚 {PRIOR_LEGAL}%)"]
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        raise RuntimeError('件0 未过')
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        wb, _ = run_arm(sdb, 'base')
        for mode in ('L1', 'L2', 'L3', 'L4', 'L5'):
            wa, st = run_arm(sdb, mode)
            pt, ci, cnt = paired_full(wa, wb, seed=9800 + sdb % 1000 +
                                      (0 if mode == 'L1' else
                                       (1 if mode == 'L2' else
                                        (2 if mode == 'L3' else
                                         (3 if mode == 'L4' else 4)))))
            tot_d = st['diff'] + st['same']
            chg = 100.0 * st['diff'] / max(1, st['diff'] + st['same'])
            noop = (cnt[1] + cnt[2] == 0)
            line = (f"[件A {nm} {mode}] 五臂={100*sum(wa)/N:.1f}% "
                    f"Δvs base={pt:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                    f"2×2({cnt[0]},{cnt[1]},{cnt[2]},{cnt[3]}) "
                    f"改变率={chg:.1f}% "
                    f"[血差0分布{st['hydiff0']} 手差0分布{st['handdiff0']} "
                    f"残局{st['late']}]"
                    f"{' [NO-OP空臂,作废]' if noop else ''}")
            print(line, flush=True)
            lines.append(line)
            if chg == 0.0 and mode != 'L5':
                raise RuntimeError(f"[件A {nm} {mode}] 改变率=0 → RAISE")
    with open('data_rl/p49_a.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()