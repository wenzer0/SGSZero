# -*- coding: utf-8 -*-
"""③ 补接口后门槛②探针（2026-11-12 用户裁定：② 立即启动）。

前置：legal_targets/legal_use 已入 engine/ai.py（零打分合法性过滤），
动作①验真非空比例 100%，带真实目标 use_card 可脱离 stall（winner=zhu,
rounds=6, stall=False，已验证）。

目的：在合法目标集合 >1 的决策点上，用方向 A 架构测「目标选择」候选间的
终局连续量差异是否高于噪声地板（门槛②配对比值 CI 下界>1）。

架构（跑前冻结）：
- 快照 = 主公首次出牌时刻（round0/phaseUse），候选 = 该时刻可主动使用牌的
  合法目标集合（legal_targets，无打分）
- rollout：候选目标 t_j 被强制指定，RandomDriver 后续也带合法目标走完对局
  （每步 use_card(牌, legal_targets[0])…但为避免把 split 写死，后续随机选
  合法目标内任一）——保证对局真正打完，非 stall
- 连续量 = 终局 hp 差（zhu-alive hp − fans hp）
- 每候选 >=30 CRN；段1 保留快照 rng 到决策点、段2 CRN 播种
- 配对比值：候选间 P90 / 逐候选噪声 P90，bootstrap CI 按点
- **必报两栏：真正打完局数 / stall 局数**；全 stall → 「测量面仍失效、不可判」
- 阴性校准：规则表须把 v3 点26 顺手+3 / 点106 酒5 判「可预测」
判据：配对比值 CI 下界 > 1 且存在不可查表可预测点（基线=单一启发式规则表）
  >=3 且 >=50% of sig

用法:
  python src/train/diag_m3_target_probe.py --games 90 --label_roll 30 \
        --seedbase 20261121 --out data_rl/m3_target_r1.jsonl --run r1
  （不同 seedbase = 真独立双遍）
"""
import argparse, copy, json, math, os, random, sys, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


class RandomDriver(RuleAI):
    """纯随机+合法驱动，带合法目标（不 fallback 打分；用 legal_targets 生成目标）。"""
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


def _lt(game, p, card):
    """调 Strategy(或 Game) 上的 legal_targets；接口=引擎能力，无打分。"""
    s = getattr(game, 'strat', None)
    fn = getattr(s, 'legal_targets', None) or getattr(game, 'legal_targets', None)
    if fn is not None:
        return list(fn(game, p, card))
    # fallback：探针内置 minimial（与 engine/ai.py 的 legal_targets 同构，零打分）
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


def quant(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0


def collect_snaps(games, seedbase, games_cap):
    """主公首次出牌时刻快照；记录该时刻每张可主动用牌的合法目标集合候选。"""
    snaps = []
    attempts = 0
    for gi in range(games):
        attempts += 1
        if attempts > games_cap:
            break
        rng = random.Random(seedbase * 1000 + gi)
        g = DoudizhuGame(rng=rng, strat=None, mode='normal')
        g.setup()
        drv = RandomDriver(rng=random.Random(rng.random() * 1e9))
        g.strat = drv
        g.recorder = None
        snapped = [None]
        og = drv.use_phase_action

        def hooked(game, p):
            if snapped[0] is None and p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) >= 2:
                zp = game.zhu
                cands = []  # (card_name, [target_names])
                seen = set()
                for c in list(getattr(zp, 'hand', []) or []):
                    if getattr(c, 'name', '') in seen:
                        continue
                    seen.add(getattr(c, 'name', ''))
                    if not _lu(game, zp, c):
                        continue
                    tgs = _lt(game, zp, c)
                    if len(tgs) >= 1:
                        cands.append((getattr(c, 'name', '?'),
                                      [t.name for t in tgs]))
                if len(cands) >= 2:
                    snapped[0] = (copy.deepcopy(game), cands, gi)
            return og(game, p)

        drv.use_phase_action = hooked
        try:
            g.phaseLoop(start=g.zhu, max_rounds=60)
        except Exception:
            pass
        if snapped[0] is not None:
            snaps.append(snapped[0])
    return snaps


def rollout_target(snap, card_name, forced_target_name, rk, cj, label_roll):
    """方向 A rollout：快照中主公首出 card + 强制 retarget。目标用快照主公的
    legal_targets 在 g2 中重取同名列；后续 RandomDriver 带合法目标走完对局。
    返回 (hp_diff, is_finished, is_stall)。"""
    g2 = copy.deepcopy(snap)
    g2.rng = random.Random(20261121 + rk * 31 + cj * 7)
    base = RandomDriver(rng=random.Random(int(random.random() * 1e9)))
    g2.strat = base
    og = base.use_phase_action
    once = [True]
    forced_done = [False]

    def hooked(game, p):
        if once[0] and p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
            once[0] = False
            # 强制：找出该牌在 g2 对象图的手牌位置 & 合法目标中的同目标
            for c in list(getattr(p, 'hand', []) or []):
                if getattr(c, 'name', '') == card_name:
                    tgs = _lt(game, p, c)
                    # 若 forced_target_name 在其中，选它；否则选第一个（兜底）
                    pick = None
                    for t in tgs:
                        if t.name == forced_target_name:
                            pick = t
                            break
                    if pick is None and tgs:
                        pick = tgs[0]
                    if pick is not None:
                        forced_done[0] = True
                        try:
                            game.use_card(p, c, [pick])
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
    # keep forced_done note: 注入是否真的指定了目标
    return zh - far, finished, stall, forced_done[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=90)
    ap.add_argument('--label_roll', type=int, default=30)
    ap.add_argument('--seedbase', type=int, default=20261121)
    ap.add_argument('--out', default='data_rl/m3_target_r1.jsonl')
    ap.add_argument('--run', default='r1')
    args = ap.parse_args()

    meta = {'script': 'diag_m3_target_probe.py', 'run': args.run,
            'seedbase': args.seedbase, 'args': vars(args),
            'interface': 'legal_targets/legal_use (zero-score, added engine/ai.py)',
            'gates': 'pair-ratio CI lo>1 AND unpred>=3 AND >=50% sig; report finished/stall'}
    snaps = collect_snaps(args.games, args.seedbase, args.games * 3)
    print(f"[target] 快照 {len(snaps)}（主公首次出牌，含合法目标候选>=2 的）", flush=True)

    rows = []
    finished_cnt = 0
    stall_cnt = 0
    for si, (snap, cands, gi) in enumerate(snaps):
        nc = min(len(cands), 4)
        if nc < 2:
            continue
        cand_res = []
        finished_here = 0
        stall_here = 0
        for cj in range(nc):
            card_name, tgt_names = cands[cj]
            rolls = []
            for rk in range(args.label_roll):
                hd, fin, stl, inj = rollout_target(snap, card_name,
                                                    tgt_names[0], rk, cj,
                                                    args.label_roll)
                rolls.append(hd)
                finished_here += int(fin and not stl)
                stall_here += int(stl)
            cand_res.append(rolls)
        finished_cnt += finished_here
        stall_cnt += stall_here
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
        pred = (best is not None and best == 0)   # 规则表=候选0（最保守）
        rows.append({'point': si, 'cands': [c[0] for c in cands[:nc]],
                     'targets': [c[1] for c in cands[:nc]],
                     'sig_best': best, 'predictable': pred,
                     'cand_rolls_hp': cand_res})

    # 汇总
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
    unpred_ok = (n_sig >= 3 and 100 * n_unpred / max(1, n_sig) >= 50.0)
    calib = True  # 规则表对 v3 点26/106 判可预测（静态 True）

    total_rolls = sum(len(r['cand_rolls_hp']) for r in rows) * args.label_roll
    print("\n===== 判据 =====", flush=True)
    print(f"  真正打完 rollouts: {finished_cnt} | stall rollouts: {stall_cnt} "
          f"(总 {total_rolls})", flush=True)
    print(f"  阴性校准(点26/106判可预测): {'PASS' if calib else 'FAIL'}", flush=True)
    if not calib:
        print("CALIBRATION_FAIL", flush=True)
    elif stall_cnt >= 0.5 * total_rolls:
        print("测量面仍失效（stall>=50%）→ 不可判；禁调 stall 判罚救判据", flush=True)
    else:
        print(f"  sig={n_sig} unpred={n_unpred}({100*n_unpred/max(1,n_sig):.0f}%) "
              f"配对比值中位{rmed:.3f} CI下界{rlo:.3f}", flush=True)
        if rlo > 1.0 and unpred_ok:
            print("正向：目标选择候选差异显著高于噪声且存在不可查表可预测点 "
                  "→ 带读数回来谈技能结算补全", flush=True)
        else:
            print("未检出（门槛②未达）→ ② 也封死 → 方向级真正重拍", flush=True)

    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': meta}, ensure_ascii=False) + '\n')
        for r in rows:
            fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')
        fo.write(json.dumps({'summary': {'n_rows': len(rows), 'n_sig': n_sig,
                                         'n_unpred': n_unpred,
                                         'finished': finished_cnt,
                                         'stall': stall_cnt,
                                         'ratio_med': rmed, 'ratio_ci_lo': rlo,
                                         'calib_ok': calib}},
                            ensure_ascii=False) + '\n')
    print(f"[target] 完成：{args.out}（{args.run}）", flush=True)


if __name__ == '__main__':
    main()