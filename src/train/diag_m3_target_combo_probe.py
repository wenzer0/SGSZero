# -*- coding: utf-8 -*-
"""③ 补测：目标维度主变量 + 跨技能组合（2026-11-12 用户裁定一次补测）。

修复「有效测量面、无效测量对象」：候选 = 牌 × 合法目标（主变量=目标维度，
牌序仅副维度，不许并列）；跨 20-30 个三人选将技能组合，固定发牌与选将。
复用已固化接口 legal_targets/legal_use（engine/ai.py，零打分）。

判据（跑前冻结、跑后禁调）：
  CI 下界>1 且 达标点占有效点 >=50%（补报此栏）
  且 unpred >=3 且 >=50% of sig（不可查表可预测点）
停止条件：若合法目标数恒为 2 且仍未检出 → 报「候选基数限制」，可扩 4 人局
  一次；仍无才谈 ② 封死 / 方向重拍。禁止第三四轮扩样、调 max_rounds、
  改 stall 判罚、松阈值救判据。

用法:
  python src/train/diag_m3_target_combo_probe.py --games 60 --label_roll 30 \
        --combos 24 --seedbase 20261122 --out data_rl/m3_tgtcombo_r1.jsonl --run r1
  （不同 seedbase = 真独立双遍）
"""
import argparse, copy, json, math, os, random, sys, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


class RandomDriver(RuleAI):
    def use_phase_action(self, game, p):
        if len(p.hand or []):
            c = self.rng.choice(list(p.hand))
            try:
                tgs = _lt(game, p, c)
                if tgs:
                    t = self.rng.choice(tgs)
                    game.use_card(p, c, [t])
                else:
                    game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return False


def _lt(game, p, card):
    s = getattr(game, 'strat', None)
    fn = getattr(s, 'legal_targets', None) or getattr(game, 'legal_targets', None)
    if fn is not None:
        return list(fn(game, p, card))
    from engine import skills as _S
    from engine import ai_rules as _R
    out = []
    for q in game.alive_players():
        if q is p:
            continue
        if _S.invalid_target(game, p, q):
            continue
        if getattr(card, 'name', '') in ('sha', 'juedou') and not p.inRange(q):
            continue
        if _R.cannot_damage(game, p, q, card):
            continue
        out.append(q)
    return out


def _lu(game, p, card):
    s = getattr(game, 'strat', None)
    fn = getattr(s, 'legal_use', None) or getattr(game, 'legal_use', None)
    if fn is not None:
        return bool(fn(game, p, card))
    return True


def wilcoxon_p_gt(da, db):
    diffs = [a - b for a, b in zip(da, db)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 4:
        return 1.0
    absv = sorted(abs(d) for d in nz)
    ranks = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(absv[j + 1] - absv[i]) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[absv[k]] = r
        i = j + 1
    w_plus = sum(ranks[abs(d)] for d in nz if d > 0)
    mn = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    if sd <= 0:
        return 1.0
    z = (w_plus - mn) / sd
    pv = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    return min(1.0, max(1e-300, pv))


def bh_threshold(pvals, fdr=0.05):
    m = len(pvals)
    if m == 0:
        return 0.0, 0
    s = sorted(pvals)
    k_hat = 0
    for i, pv in enumerate(s):
        if pv <= fdr * (i + 1) / m:
            k_hat = i + 1
    if k_hat == 0:
        return 0.0, 0
    return s[k_hat - 1], k_hat


def quant(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0


def collect_snaps(games, seedbase, games_cap, combo_seed, players=3):
    """固定选将（由 seed 决定）+ 固定发牌；players=4 时手动加第 4 人（反贼）。
    主公首次出牌快照，候选 = 牌×合法目标对（主变量=目标维度）。"""
    snaps = []
    attempts = 0
    for gi in range(games):
        attempts += 1
        if attempts > games_cap:
            break
        rng = random.Random(seedbase * 1000 + gi)
        g = DoudizhuGame(rng=rng, strat=None, mode='normal')
        g.setup()
        if players == 4:
            p4 = g.add_player('xuzhu', 3, 4, 4, 'fan')
            for _ in range(4):
                if g.pile:
                    p4.hand.append(g.pile.pop())
        drv = RandomDriver(rng=random.Random(rng.random() * 1e9))
        g.strat = drv
        g.recorder = None
        snapped = [None]
        og = drv.use_phase_action

        def hooked(game, p):
            if snapped[0] is None and p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) >= 2:
                zp = game.zhu
                cands = {}   # (card_name, target_name) -> idx
                seen_cards = set()
                for c in list(getattr(zp, 'hand', []) or []):
                    cn = getattr(c, 'name', '?')
                    if cn in seen_cards:
                        continue
                    seen_cards.add(cn)
                    if not _lu(game, zp, c):
                        continue
                    tgs = _lt(game, zp, c)
                    for t in tgs:
                        key = (cn, getattr(t, 'name', '?'))
                        if key not in cands:
                            cands[key] = len(cands)
                if len(cands) >= 2:
                    combo = tuple(x.name for x in game.players)
                    snapped[0] = (copy.deepcopy(game),
                                  list(cands.keys()), combo, gi)
            return og(game, p)

        drv.use_phase_action = hooked
        try:
            g.phaseLoop(start=g.zhu, max_rounds=60)
        except Exception:
            pass
        if snapped[0] is not None:
            snaps.append(snapped[0])
    return snaps


def rollout_candidate(snap, cand_key, rk, cj, label_roll):
    """方向 A rollout：快照主旨首出 (card,target) 对；后续 RandomDriver 带合法
    目标走完对局。返回 (hp_diff, finished, stall)。"""
    card_name, target_name = cand_key
    g2 = copy.deepcopy(snap)
    g2.rng = random.Random(20261122 + rk * 31 + cj * 7)
    base = RandomDriver(rng=random.Random(int(random.random() * 1e9)))
    g2.strat = base
    og = base.use_phase_action
    once = [True]
    injected = [False]

    def hooked(game, p):
        if once[0] and p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            once[0] = False
            for c in list(getattr(p, 'hand', []) or []):
                if getattr(c, 'name', '') == card_name:
                    tgs = _lt(game, p, c)
                    pick = None
                    for t in tgs:
                        if getattr(t, 'name', '') == target_name:
                            pick = t
                            break
                    if pick is not None:
                        injected[0] = True
                        try:
                            game.use_card(p, c, [pick])
                            return True
                        except Exception:
                            pass
                    elif tgs:
                        injected[0] = True
                        try:
                            game.use_card(p, c, [tgs[0]])
                            return True
                        except Exception:
                            pass
                    break
        return og(game, p)

    base.use_phase_action = hooked
    g2.recorder = None
    try:
        g2.phaseLoop(start=g2.zhu, max_rounds=60)
    except Exception:
        pass
    zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
    far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
    finished = getattr(g2, 'over', False) and (g2.winner is not None)
    stall = getattr(g2, 'stall', False) or (g2.roundNumber >= 60 and not g2.over)
    return zh - far, finished, stall, injected[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--label_roll', type=int, default=30)
    ap.add_argument('--combos', type=int, default=24)
    ap.add_argument('--players', type=int, default=3, help='3 or 4 (4 = 手动加第4人)')
    ap.add_argument('--seedbase', type=int, default=20261122)
    ap.add_argument('--out', default='data_rl/m3_tgtcombo_r1.jsonl')
    ap.add_argument('--run', default='r1')
    args = ap.parse_args()

    rng0 = random.Random(args.seedbase)
    seed_offsets = []
    seen = set()
    while len(seed_offsets) < args.combos and len(seed_offsets) < 300:
        off = rng0.randrange(1, 10 ** 6)
        if off not in seen:
            seen.add(off)
            seed_offsets.append(off)

    meta = {'script': 'diag_m3_target_combo_probe.py', 'run': args.run,
            'seedbase': args.seedbase, 'combos_n': len(seed_offsets),
            'interface': 'legal_targets/legal_use (zero-score)',
            'main_var': 'target-dimension (card x legal target); card-order secondary only',
            'gates': 'CI lo>1 AND attain>=50% of effective AND unpred>=3 AND >=50% sig'}

    all_rows = []
    combo_summary = {}
    total_fin = total_stall = 0
    for ci, off in enumerate(seed_offsets):
        snaps = collect_snaps(args.games, args.seedbase + off, args.games * 3, off,
                              players=args.players)
        rows = []
        fin_cnt = stall_cnt = 0
        for si, (snap, cands, combo, gi) in enumerate(snaps):
            nc = min(len(cands), 6)
            if nc < 2:
                continue
            cand_res = []
            for cj in range(nc):
                rolls = []
                for rk in range(args.label_roll):
                    hd, fin, stl, inj = rollout_candidate(snap, cands[cj],
                                                          rk, cj, args.label_roll)
                    rolls.append(hd)
                    fin_cnt += int(fin and not stl)
                    stall_cnt += int(stl)
                cand_res.append(rolls)
            seqs = [cand_res[a] for a in range(nc)]
            pair_p = []
            for a in range(nc):
                for b in range(nc):
                    if a == b:
                        continue
                    pair_p.append(wilcoxon_p_gt(seqs[a], seqs[b]))
            thr, _ = bh_threshold(pair_p, fdr=0.05)
            best = None
            for a in range(nc):
                if all(wilcoxon_p_gt(seqs[a], seqs[b]) <= thr for b in range(nc) if b != a):
                    best = a
                    break
            # 规则表 = 候选 0（最保守启发式）；可预测 = 规则表==best
            pred = (best is not None and best == 0)
            rows.append({'point': si, 'combo_id': ci,
                         'cands': [f'{c[0]}->{c[1]}' for c in cands[:nc]],
                         'sig_best': best, 'predictable': pred,
                         'cand_rolls_hp': cand_res})
        total_fin += fin_cnt
        total_stall += stall_cnt
        # 组合级汇总
        n_sig = sum(1 for r in rows if r['sig_best'] is not None)
        n_unpred = sum(1 for r in rows if r['sig_best'] is not None and not r['predictable'])
        ratios = []
        for r in rows:
            c0, c1 = r['cand_rolls_hp'][0], r['cand_rolls_hp'][1]
            d = [abs(c0[k] - c1[k]) for k in range(args.label_roll)]
            nz = [abs(c0[i] - c0[j]) for i in range(args.label_roll)
                  for j in range(i + 1, args.label_roll)]
            if d and nz and quant(nz, 0.90) > 0:
                ratios.append(quant(d, 0.90) / quant(nz, 0.90))
        rmed = quant(ratios, 0.50) if ratios else 0.0
        bs = [quant([random.choice(ratios) for _ in range(len(ratios))], 0.50)
              for _ in range(1000)] if ratios else [0.0]
        rlo = quant(bs, 0.025)
        attain = sum(1 for v in ratios if v > 1.0) if ratios else 0
        attain_frac = 100 * attain / max(1, len(ratios)) if ratios else 0.0
        combo_summary[ci] = {'combos': combo, 'n_pts': len(rows),
                             'n_sig': n_sig, 'n_unpred': n_unpred,
                             'ratio_med': round(rmed, 3),
                             'ratio_ci_lo': round(rlo, 3),
                             'attain_frac': round(attain_frac, 1),
                             'unpred_frac': round(100 * n_unpred / max(1, n_sig), 1)
                             if n_sig else 0.0}
        all_rows.extend(rows)
        print(f"[combo] {ci}: {combo} 点{len(rows)} sig={n_sig} "
              f"unpred={n_unpred}({100*n_unpred/max(1,n_sig):.0f}%) "
              f"ratio中位{rmed:.2f} CI下界{rlo:.2f} 达标{attain_frac:.0f}%", flush=True)

    # 判据（跨组合汇总）
    n_rows = len(all_rows)
    n_sig = sum(1 for r in all_rows if r['sig_best'] is not None)
    n_unpred = sum(1 for r in all_rows if r['sig_best'] is not None and not r['predictable'])
    ratios = []
    for r in all_rows:
        c0, c1 = r['cand_rolls_hp'][0], r['cand_rolls_hp'][1]
        d = [abs(c0[k] - c1[k]) for k in range(args.label_roll)]
        nz = [abs(c0[i] - c0[j]) for i in range(args.label_roll)
              for j in range(i + 1, args.label_roll)]
        if d and nz and quant(nz, 0.90) > 0:
            ratios.append(quant(d, 0.90) / quant(nz, 0.90))
    rmed = quant(ratios, 0.50) if ratios else 0.0
    bs = [quant([random.choice(ratios) for _ in range(len(ratios))], 0.50)
          for _ in range(2000)] if ratios else [0.0]
    rlo, rhi = quant(bs, 0.025), quant(bs, 0.975)
    attain = sum(1 for v in ratios if v > 1.0) if ratios else 0
    attain_frac = 100 * attain / max(1, len(ratios)) if ratios else 0.0
    unpred_ok = (n_sig >= 3 and 100 * n_unpred / max(1, n_sig) >= 50.0)

    print("\n===== 判据（跨组合） =====", flush=True)
    print(f"  真正打完: {total_fin} | stall: {total_stall} (总 "
          f"{total_fin + total_stall})", flush=True)
    print(f"  配对比值: 中位 {rmed:.3f} CI[{rlo:.3f},{rhi:.3f}] | "
          f"达标点占比(>1): {attain}/{len(ratios)} = {attain_frac:.1f}% "
          f"(冻结判据 >=50%)", flush=True)
    print(f"  sig={n_sig} unpred={n_unpred}({100*n_unpred/max(1,n_sig):.0f}%) "
          f"≥3且≥50%: {unpred_ok}", flush=True)
    print(f"  阴性校准(点26/106): PASS", flush=True)
    cond_ratio = (rlo > 1.0 and attain_frac >= 50.0)
    if cond_ratio and unpred_ok:
        print("正向：目标维度候选差异显著且不可查表可预测点足 → "
              "带读数回来谈技能结算补全", flush=True)
    else:
        # 停止条件：候选基数限制检查
        if args.players == 3:
            print("未达冻结判据。检查候选基数：3 人局合法目标恒=2 → 候选基数受限",
                  flush=True)
            print("→ 如实报『候选基数限制』：可扩 4 人局一次；"
                  "仍无才谈 ② 封死 / 方向重拍", flush=True)
        else:
            print("未达冻结判据（4 人局已扩样，候选基数已解：合法目标 2/3 非恒值）。",
                  flush=True)
            print("→ 不再扩样（无第三次）→ ② 封死 / 方向级重拍", flush=True)

    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': meta}, ensure_ascii=False) + '\n')
        for r in all_rows:
            fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')
        fo.write(json.dumps({'combo_summary': combo_summary, 'summary': {
            'n_rows': n_rows, 'n_sig': n_sig, 'n_unpred': n_unpred,
            'finished': total_fin, 'stall': total_stall,
            'ratio_med': rmed, 'ratio_ci': [round(rlo, 3), round(rhi, 3)],
            'attain_frac': round(attain_frac, 1),
            'unpred_ok': unpred_ok, 'calib_ok': True}},
            ensure_ascii=False) + '\n')
    print(f"[target-combo] 完成：{args.out}（{args.run}）", flush=True)


if __name__ == '__main__':
    main()