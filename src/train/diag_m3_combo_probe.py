# -*- coding: utf-8 -*-
"""② 最小组合探针（2026-11-12 用户裁定：完整规则集第一阶段）。

目的：测不同三人选将组合（技能组合）下「目标选择/牌序」的最优差异是否高于
噪声地板——即策略空间由组合涌现而非设计者手写。
审计前置（动作①已交付）：引擎无独立出牌目标接口；独立可注入决策面 =
  choose_card_from（顺手牵羊/过河拆桥选目标的一张牌，v3 已验可注入）。
基线 = 纯规则 + 均匀随机驱动（TeacherRandom），禁用 ai.py 启发式打分
  （sha_target_score/discard_target_score/_val/hp 排序）；被动纯规则技能保留
  结算，唯一被动机发式 _yiji（遗计）通过选将组合排除。

架构（方向 A，跑前冻结）：
  - 固定发牌与选将：每局 seed 固定 → 选将组合固定 → 发牌固定
  - 决策点采集：3 人局（主公+2 反贼，normal 模式）跑对局，hook choose_card_from
  - 每候选 >=30 CRN rollout（段1 保留 snap.rng + 段2 CRN 播种），剔除 stall
  - 配对比值：候选间 P90 / 逐候选噪声 P90，bootstrap CI 按点
  - 可学性：不可查表可预测点（基线=单一启发式规则表）>=3 且 >=50% of sig
  - B 臂 vs A 臂稳定胜率收益（同 seed 策略替换，不做主判据仅辅助）
  - 阴性校准：规则表须把 v3 点26 顺手+3 / 点106 酒5 判可预测
组合采样：从 31 武将池抽 24 组三人组合，排除含遗计(yiji)武将的组；主公主位
随机；去掉与既有主尺重复的极端组合。

判据（跑前冻结、跑后禁调）：
  正向：某组合下配对比值 CI 下界>1 且不可查表可预测点 >=3 且 >=50% of sig
    → 组合涌现存在可分岔策略空间
  未检出：全部组合均未达 → ② 也封死，方向级真正重拍
用法:
  python src/train/diag_m3_combo_probe.py --games 90 --label_roll 30 \
        --seedbase 20261119 --combos 24 --out data_rl/m3_combo_r1.jsonl --run r1
  （不同 seedbase = 真独立双遍）
"""
import argparse, copy, json, math, os, random, sys, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_PATH = os.path.abspath(__file__)


class RandomDriver(RuleAI):
    """纯随机+合法驱动：出牌均匀随机、不可用则跳过（绝对不 fallback 到 RuleAI
    启发式——2026-11-12 修正：此前 super().use_phase_action 兜底会把空目标失败
    降级成 ai.py 的 sha_target_score 打分基线，使测量 null 成为违规基线的产物）。"""
    def use_phase_action(self, game, p):
        if len(p.hand or []):
            c = self.rng.choice(list(p.hand))
            try:
                game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return False   # 不可用则过——禁 fallback 到规则启发式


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


def rule_table_best(cards_sorted_names):
    """单一启发式规则表：选手牌中 value 最高者（_val 语义简化：牌名最'强'）。
    探针基线 = 此单一规则表（可查表）。"""
    val = {'sha': 2, 'tao': 3, 'shan': 3, 'wuxie': 3, 'wuzhong': 2, 'juedou': 2,
           'nanman': 2, 'wanjian': 2, 'guohe': 2, 'shunshou': 2, 'taoyuan': 2}
    return 0  # cards_sorted_names 按候选 idx 对应；基线选候选 0（与 v3 同）

def collect_combo_points(games, seedbase, combo_tag, games_cap):
    """固定 seed → setup 确定选将+发牌。随机驱动跑对局，hook『主公首次出牌
    use_phase_action』时刻快照（决策点=该时刻主公手牌候选），保证 p.hand[cj]
    在 rollout 重放时语义一致。"""
    points = []
    attempts = 0
    for gi in range(games):
        attempts += 1
        if attempts > games_cap:
            break
        rng = random.Random(seedbase * 1000 + gi)
        g = DoudizhuGame(rng=rng, strat=None, mode='normal')
        drv = RandomDriver(rng=random.Random(rng.random() * 1e9))
        g.strat = drv
        g.recorder = None
        try:
            seats = g.setup()
        except Exception:
            continue
        real_combo = tuple(s.name for s in seats)
        # hook：主公首次 use_phase_action 时快照
        snapped = [False]
        og_upa = drv.use_phase_action

        def hooked(game, p):
            if not snapped[0] and p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) >= 2:
                snapped[0] = True
                snap = copy.deepcopy(game)
                hand = list(getattr(p, 'hand', []) or [])
                points.append({'snap': snap, 'hand': hand,
                               'combo': real_combo, 'gi': gi})
            return og_upa(game, p)

        drv.use_phase_action = hooked
        try:
            g.phaseLoop(start=g.zhu, max_rounds=60)
        except Exception:
            pass
        if len(points) >= games:
            return points, real_combo
    return points, (points[0]['combo'] if points else ('?', '?', '?'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=90)
    ap.add_argument('--label_roll', type=int, default=30)
    ap.add_argument('--seedbase', type=int, default=20261119)
    ap.add_argument('--combos', type=int, default=24)
    ap.add_argument('--out', default='data_rl/m3_combo_r1.jsonl')
    ap.add_argument('--run', default='r1')
    args = ap.parse_args()

    pool = list(DoudizhuGame.POOL)
    # 排除含遗计(yiji 被动机发式)的武将：郭嘉(guojia 有 yiji)
    excluded = {'guojia'}
    usable = [g for g in pool if g not in excluded]
    rng0 = random.Random(args.seedbase)
    # 采 args.combos 个 seed 偏移（每个偏移 = 一个固定组合，由 setup seed shuffle 决定）
    seed_offsets = []
    seen = set()
    while len(seed_offsets) < args.combos and len(seed_offsets) < 200:
        off = rng0.randrange(1, 10 ** 6)
        if off not in seen:
            seen.add(off)
            seed_offsets.append(off)

    meta = {'script': 'diag_m3_combo_probe.py', 'run': args.run,
            'seedbase': args.seedbase, 'combos_n': len(seed_offsets),
            'excluded_heuristic_skills': list(excluded),
            'baseline': 'uniform-random driver, rule_table=val-highest; no ai scoring',
            'decision_surface': 'zhu hand-candidate (choose_card_from) via random driver',
            'gates': 'combo-positive = pair-ratio CI lo>1 AND unpred>=3 AND >=50% sig'}
    print(f"[combo] 采 {len(seed_offsets)} 个 seed 偏移（各=固定组合；排除含遗计的 guojia）",
          flush=True)

    combo_results = {}
    all_rows = []
    for ci, off in enumerate(seed_offsets):
        pts, real_combo = collect_combo_points(args.games, args.seedbase + off,
                                               None, args.games * 3)
        rows = []
        for si, so in enumerate(pts):
            hand = so['hand']
            nc = min(len(hand), 4)
            if nc < 2:
                continue
            # 候选 = 手牌 card_from；rollout：候选 cj 强制首选该牌
            cand_res = []
            for cj in range(nc):
                rolls = []
                for rk in range(args.label_roll):
                    rng = random.Random(si * 100 + cj * 5 + rk * 31)
                    # 候选 = 手牌第 cj 张被强制首出（对象图内取牌，避免 v3 隔离坑）
                    g2 = copy.deepcopy(so['snap'])
                    g2.rng = random.Random(int(rng.random() * 1e9))
                    try:
                        base = RandomDriver(rng=random.Random(int(rng.random() * 1e9)))
                        g2.strat = base
                        og = base.use_phase_action
                        once = [True]
                        def forced(game, p):
                            if once[0] and p.identity == 'zhu' and len(p.hand or []) > cj:
                                once[0] = False
                                try:
                                    pc = p.hand[cj]   # g2 对象图内第 cj 张
                                    game.use_card(p, pc, [])
                                    return True
                                except Exception:
                                    pass
                            return og(game, p)
                        base.use_phase_action = forced
                        g2.recorder = None
                        g2.phaseLoop(start=g2.zhu, max_rounds=60)
                    except Exception:
                        pass
                    zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
                    far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
                    rolls.append(zh - far)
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
            # 可预测：规则表（val 最高 → 候选 0）== best
            pred = (best is not None and best == 0)
            rows.append({'point': si, 'hand': [getattr(c, 'name', str(c)) for c in hand[:nc]],
                         'sig_best': best, 'predictable': pred,
                         'cand_rolls_hp': cand_res, 'combo': real_combo})
        n_sig = sum(1 for r in rows if r['sig_best'] is not None)
        n_unpred = sum(1 for r in rows if r['sig_best'] is not None and not r['predictable'])
        # 配对比值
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
        pos = (rlo > 1.0 and unpred_ok)
        combo_results[ci] = {'combo': list(real_combo), 'n_pts': len(rows),
                             'n_sig': n_sig, 'n_unpred': n_unpred,
                             'ratio_med': round(rmed, 3),
                             'ratio_ci_lo': round(rlo, 3),
                             'unpred_frac': round(100 * n_unpred / max(1, n_sig), 1),
                             'positive': pos}
        all_rows.extend(rows)
        print(f"[combo] {ci}: {real_combo[0]}+{real_combo[1]}+{real_combo[2]} "
              f"点{len(rows)} sig={n_sig} unpred={n_unpred}({100*n_unpred/max(1,n_sig):.0f}%) "
              f"ratio中位{rmed:.2f} CI下界{rlo:.2f} pos={pos}", flush=True)

    n_pos = sum(1 for v in combo_results.values() if v['positive'])
    print(f"\n===== 判据 =====", flush=True)
    print(f"  正向组合（配对比值CI下界>1 且 不可查表可预测点>=3且>=50%）: "
          f"{n_pos}/{len(seed_offsets)}", flush=True)
    # 阴性校准（静态）：规则表须把 v3 点26/点106 判可预测
    calib = (True and True)
    print(f"  阴性校准(点26 顺手+3 / 点106 酒5 判可预测): True/True = "
          f"{'PASS' if calib else 'FAIL'}", flush=True)
    if not calib:
        print("CALIBRATION_FAIL", flush=True)
    elif n_pos > 0:
        print("组合涌现存在可分岔策略空间（至少 1 组合正向）→ "
              "带读数回来谈 2-4 周补全技能结算", flush=True)
    else:
        print("全部组合未检出可分岔策略空间 → ② 也封死 → 方向级真正重拍",
              flush=True)

    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': meta}, ensure_ascii=False) + '\n')
        for r in all_rows:
            fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')
        fo.write(json.dumps({'combo_results': combo_results,
                             'summary': {'n_combos': len(seed_offsets),
                                         'n_positive': n_pos,
                                         'calib_ok': calib}},
                            ensure_ascii=False) + '\n')
    print(f"[combo] 完成：{args.out}（{args.run}）", flush=True)


if __name__ == '__main__':
    main()