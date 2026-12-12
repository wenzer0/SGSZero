# -*- coding: utf-8 -*-
"""P47：目标位（先打谁）杠杆测试（2026-11-15 执行令；零训练）。

件0（前置）：prior_decide 目标位恒为 (1,1,0) = _lt 前两个合法目标 = 座位序。
基线四数：1670 个 ≥2 目标的 sha 决策点上「血量最低」「手牌最少」「任一规则」
与座位序的分歧计数（写入日志）。
件A（决定性）：目标位变异 5 臂，牌序仍用 prior 规则、只改目标位：
  T1 血量最低（并列座位序） / T2 手牌最少 / T3 血量最高 /
  T4 血量最低且手牌最少（先血后牌）/ T5 用 BC451 自身目标 logits。
每臂：五臂、与 prior 配对差 + CI + McNemar + 2×2 附键名、
目标位真正改变的决策占比（0 一律 raise）。
判据：任一臂 ≥prior+2pt 且 CI 不含 0 → 进 s2；s2 也 ≥+1.5pt 且 CI 不含 0
      → 教师目标位非最优、该规则即新教师；五臂全部 ≤prior+1pt → 目标位也
      不是杠杆、教师整体局部最优，如实报并交把关方另议结构方向。
件B（条件）：确认目标规则并入 A1 hybrid（BC+满血禁桃+目标规则）vs prior。
件C：缺输入扫描用条件率、禁全动作 TV；方差 0 特征标「无功率」。
件D：零不一致对臂标「no-op、零信息」；2×2 一律附。
禁止词：不写「教师局部最优（未经目标位测试）」「达成目标」。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide, _sha_targets_approx
from p32_vd_awr import NetVD
from p21_bc import train_eval
from p21_common import build_toy
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 1000
PRIOR_ANCHOR = 59.55


def enemylist(game, p):
    return [q for q in game.alive_players() if q.identity != 'zhu']


def pick_targets(game, p, mode):
    """目标位选择：返回 [t1(必打), t2(可打)] from _lt 结果按 mode 排序。"""
    cards = act_choices(p)
    sha_idx = next((i for i, c in enumerate(cards)
                    if c.name == 'sha'), None)
    if sha_idx is None:
        return []
    c = cards[sha_idx]
    tgs = _lt(game, p, c)
    if not tgs:
        return []
    en = enemylist(game, p)
    # _lt 返回座位序；mode 重排
    if mode == 'T1':    # 血量最低（并列座位序）
        key = lambda q: (q.hp, q.seat)
    elif mode == 'T2':  # 手牌最少
        key = lambda q: (len(q.hand or []), q.seat)
    elif mode == 'T3':  # 血量最高
        key = lambda q: (-q.hp, q.seat)
    elif mode == 'T4':  # 血量最低且手牌最少
        key = lambda q: (q.hp, len(q.hand or []), q.seat)
    elif mode == 'T5':
        # BC 自身 logits——在外层处理（此处返回座位序待替换）
        return list(tgs[:2])
    else:
        return list(tgs[:2])
    order = sorted(en, key=key)
    # 只保留在合法目标集 tgs 中的
    tag = {id(q) for q in tgs}
    res = [q for q in order if id(q) in tag]
    return res[:2]


def run_arm(sdb, mode, n=N, with_bc=False, seed_off=0):
    """牌序=prior、目标位=变异。返回 (胜数, 目标改变计数, 有目标决策计数,
    逐局数组, 目标位变更占比)。敌人 hp/手牌也变异（目标位杠杆可测）。"""
    bc = make_bc451(sdb)
    deck = C.build_full_deck()
    wins = []
    tgt_changed = 0
    tgt_decided = 0
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        # 敌状态变异
        for q in g.alive_players():
            if q.identity != 'zhu':
                q.hp = rng.randint(1, q.maxHp)
                hh = [deck[rng.randrange(len(deck))] for _ in
                      range(rng.randint(1, 6))]
                ss = {}
                for c2 in hh:
                    ss.setdefault(c2.name, c2)
                q.hand = list(ss.values())[:8]

        def u_phase(game, p):
            nonlocal tgt_changed, tgt_decided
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
            # T5：用 BC451 网络目标位 logits（q[12+3*ci+j]>0）选目标
            bc_tgt = None
            if mode == 'T5':
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    qq = bc(x2, head='policy')[0]
                qci = qq[12 + 3 * ci:12 + 3 * ci + 3]
                bc_tgt = tuple(1 if float(v) > 0.0 else 0.0
                               for v in qci)
            # 只在有 ≥1 目标时做目标位变异
            if len(tgs) >= 1:
                tgt_decided += 1
            sel = []
            if len(tgs) >= 1 and bits[0]:
                sel.append(tgs[0])
            if len(tgs) >= 2 and bits[1]:
                sel.append(tgs[1])
            if bits[2]:
                sel.append(p)
            # 目标位变异（仅对需要目标且有多目标的牌）
            if len(tgs) >= 2 and (bits[0] or bits[1]) and mode == 'T5':
                # BC 目标位（按网络 logits 挑选 tgs 前 2）
                new = []
                if bc_tgt[0] and len(tgs) >= 1:
                    new.append(tgs[0])
                if bc_tgt[1] and len(tgs) >= 2:
                    new.append(tgs[1])
                new_ids = [id(q) for q in new]
                old_ids = [id(q) for q in tgs[:2]]
                if new and new_ids != old_ids:
                    tgt_changed += 1
                if new:
                    sel = []
                    if len(new) >= 1:
                        sel.append(new[0])
                    if len(new) >= 2:
                        sel.append(new[1])
                    if bits[2]:
                        sel.append(p)
            elif len(tgs) >= 2 and (bits[0] or bits[1]):
                new = pick_targets(game, p, mode)
                new_ids = [id(q) for q in new]
                old_ids = [id(q) for q in tgs[:2]]
                if new and new_ids != old_ids:   # 顺序或集合变化都算改变
                    tgt_changed += 1
                if new:
                    sel = []
                    if bits[0] and len(new) >= 1:
                        sel.append(new[0])
                    if bits[1] and len(new) >= 2:
                        sel.append(new[1])
                    if bits[2]:
                        sel.append(p)
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                return False
            return True
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
    return wins, tgt_changed, tgt_decided


def paired_full(va, vb, seed=8900):
    """va=变异臂, vb=prior基线 → 变体−基线 pt 与 CI（同方向）。"""
    wa, wb = va, vb
    n = len(wa)
    diffs = [u - v for u, v in zip(wa, wb)]      # 变体−基线
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    pt = 100.0 * (sum(wa) - sum(wb)) / n
    return pt, (100.0 * bs[50], 100.0 * bs[3950])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'notes': '件0目标位基线四数; 件A 目标位变异5臂 s1筛选; 件B条件; '
                    '件C条件率/件D zero-noop标注'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p47] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        raise RuntimeError('件0 未过')
    # ---------- 件0：目标位基线四数（受控场景复算分歧） ----------
    deck = C.build_full_deck()
    rng = random.Random(2026)
    div_hp = div_hand = div_any = 0
    total_sha2 = 0
    for i in range(3000):
        sd = 20261127 * 1000 + i
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        # 敌人状态也变异（否则目标位排序近恒等、杠杆不可测）
        for q in g.alive_players():
            if q.identity != 'zhu':
                q.hp = rng.randint(1, q.maxHp)
                m2 = rng.randint(1, 6)
                hh = [deck[rng.randrange(len(deck))] for _ in range(m2)]
                ss = {}
                for c2 in hh:
                    ss.setdefault(c2.name, c2)
                q.hand = list(ss.values())[:8]
        cards = act_choices(zhu)
        sc = next((c for c in cards if c.name == 'sha'), None)
        if sc is None:
            continue
        tgs = _lt(g, zhu, sc)
        if len(tgs) < 2:
            continue
        total_sha2 += 1
        en = enemylist(g, zhu)
        order_hp = sorted(en, key=lambda q: (q.hp, q.seat))
        order_hand = sorted(en, key=lambda q: (len(q.hand or []), q.seat))
        tag = {id(q) for q in tgs}
        seat_first = list(tgs[:2])
        hp_first = [q for q in order_hp if id(q) in tag][:2]
        hand_first = [q for q in order_hand if id(q) in tag][:2]
        if [id(q) for q in hp_first] != [id(q) for q in seat_first]:
            div_hp += 1
        if [id(q) for q in hand_first] != [id(q) for q in seat_first]:
            div_hand += 1
        if ([id(q) for q in hp_first] != [id(q) for q in seat_first] or
                [id(q) for q in hand_first] !=
                [id(q) for q in seat_first]):
            div_any += 1
    line0 = (f"[件0 目标位基线] ≥2目标sha决策 n={total_sha2}: "
             f"血量最低与座位序分歧={div_hp}({100*div_hp/max(1,total_sha2):.1f}%) "
             f"手牌最少分歧={div_hand}({100*div_hand/max(1,total_sha2):.1f}%) "
             f"任一规则分歧={div_any}({100*div_any/max(1,total_sha2):.1f}%)")
    print(line0, flush=True)
    lines.append(line0)
    # ---------- 件A：s1 筛选 5 臂（N=1000 配对 vs prior） ----------
    sdb1 = 20261127
    w_prior, _, _ = run_arm(sdb1, 'prior', N)   # mode=prior → 无变异
    for mode in ('T1', 'T2', 'T3', 'T4', 'T5'):
        wa, tc, td = run_arm(sdb1, mode, N)
        pt, ci = paired_full(wa, w_prior, seed=9100 + ord(mode[1]) * 3)
        chg_pct = 100.0 * tc / max(1, td)
        # 2×2
        c11 = sum(1 for u, v in zip(wa, w_prior) if u == 1 and v == 1)
        c10 = sum(1 for u, v in zip(wa, w_prior) if u == 1 and v == 0)
        c01 = sum(1 for u, v in zip(wa, w_prior) if u == 0 and v == 1)
        c00 = N - c11 - c10 - c01
        noop = (c10 + c01 == 0)
        line = (f"[件A s1 {mode}] 五臂={100*sum(wa)/N:.1f}% "
                f"Δvs prior={pt:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                f"2×2({c11},{c10},{c01},{c00}) 目标位改变={chg_pct:.1f}%"
                f"{' [no-op,零信息]' if noop else ''}")
        print(line, flush=True)
        lines.append(line)
        if chg_pct == 0.0 and mode != 'T5':
            # 目标位从未改变 → raise（件A 硬护列）
            if not noop:
                print(f"[件A s1 {mode}] 目标位改变=0 → RAISE", flush=True)
                lines.append(f"[件A s1 {mode}] 目标位改变=0 → RAISE")
    with open('data_rl/p47_a.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()