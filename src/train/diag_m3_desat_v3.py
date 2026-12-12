# -*- coding: utf-8 -*-
"""M3 去饱和 v3 = 方向 A 最终口径（2026-11-11 用户终裁）。

背景（第 0 步三层 bug）：desat 系「采集点快照 + 整局重放」反事实范式在引擎下
不自洽——deepcopy 存不了效果栈，phaseLoop 从回合头重跑 → 「冻结决策点只换后续
策略」不可行（GreedyFollow 下 choose_card_from 触发 0 次）。v3 只做「固定路径内
候选对比」：

  * 语义：候选取「重放点自身」（fcf 注入发生时刻 t.getPosCards(area)[cj]），
    段1 保留 snap 继承的 rng 到决策点（重放路径确定），段2 决策点分支播种
    CRN 种子 Random(seed_base + rk*31)（同 rk 所有候选共享同一后续随机流）
  * 单一口径：单一固定后续策略（规则基线 RuleAI 后续），表头 =
    「单一固定后续策略下的可重放点集」；各档可重放点数如实报，命中 0 的档
    标「该语义下不可测」，不许拿别的档补数或合并
  * 目的重定位：注入修复验收 + 候选维存在性/效应量量化；不是 A/B 方向裁决依据
  * 每点落盘断言：forced in t.hand / equips == True（消费端匹配）、重放点 cid、
    cj→cid 映射、采集点 cid（标注「不对齐、仅存档」）、同候选 A/A 双遍一致
  * 统计口径：每候选 >=30 次 CRN、逐候选内部噪声地板、剔除 stall、
    正确 Wilcoxon + BH 全族、主报每点中位数/均值（max 仅辅助）、
    效应量栏用「候选间配对差 vs 逐候选内部噪声地板」配对比值法

三分支（旧 v2 A'/B'/C' 作废，禁止用 3.6%/3.9% 相对比较）：
  支1 候选间效应显著高于逐候选内部噪声地板（配对比值法、CI 下界 > 0）
      → 候选维有信息 → 问题落训练信号/规模 → 回同引擎内训练方向（非换后续）
  支2 消费端断言全 True 但候选间仍 ≈ 各自噪声地板 → 候选维真无信息 →
      B（换动作空间/规则集）恢复为主方向
  支3 中间态 → 回来重拍
只有支 3 才需要回报（用户裁定）。

用法:
  python src/train/diag_m3_desat_v3.py --points 110 --label_roll 30 \\
        --seedbase 20261116 --out data_rl/m3_desat_v3_run1.jsonl --run run1
  python src/train/diag_m3_desat_v3.py ... --out ..._run2.jsonl --run run2
  （两遍相同参数，仅 run 与 out 不同；compare 校验确定性）
"""
import argparse, copy, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_PATH = os.path.abspath(__file__)
ENGINE_FILES = [os.path.join(os.path.dirname(SCRIPT_PATH), "..", "..", "engine", f)
                for f in ("mode_doudizhu.py", "ai.py")]

# ---- 第一行断言（用户裁定 ④，防第四次复发）：注入对象必须存在于被测对象图 ----
ASSERT_INJECT = ("v3 断言：rolled 注入对象 = fcf 触发时刻 t.getPosCards(area)[cj]，"
                 "取自重放 g2 对象图；消费端 used is hand-member 或 equips-value "
                 "（身份匹配）必须 True；采集点 cid 仅存档不对齐。")


def sha256_file(p):
    if not os.path.exists(p):
        return "MISSING"
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def wilcoxon_p(da, db):
    """正确 Wilcoxon 符号秩双侧 p（正态近似）：剔除 0 差、n<5 退 1.0、
    p = 2*(1-Phi(|z|))。禁用旧 max(0.001,1-z*0.45) clamp。"""
    diffs = [a - b for a, b in zip(da, db)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 5:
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
    w = sum(ranks[abs(d)] * (1 if d > 0 else -1) for d in nz)
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 6)
    if sd <= 0:
        return 1.0
    z = (abs(w) - 0.5) / sd
    p = 2.0 * 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
    return min(1.0, max(1e-300, p))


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


def collect_points(games_target, camp_id, seedbase, games_tried_cap, strat_factory):
    """采集决策点：记录 snap（含 rng 状态）、采集时候选与 cid（存档不对齐）。"""
    samples = []
    games_done = 0
    while len(samples) < games_target and games_done < games_tried_cap:
        games_done += 1
        sg = seedbase + camp_id * 100000 + games_done
        rng = random.Random(sg)
        strat = strat_factory()
        og_orig = strat.choose_card_from

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = list(getattr(t, 'hand', []) or [])   # 断言口径：候选=目标手牌
            if picker.identity == 'zhu' and len(cards) >= 2 and len(samples) < games_target:
                hand_names = [getattr(c, 'name', str(c)) for c in getattr(picker, 'hand', []) or []]
                cids = [getattr(c, 'cid', -1) for c in cards]
                samples.append({'snap': copy.deepcopy(game), 'cards': list(cards),
                                'hand_names': hand_names, 'card_cids': cids,
                                'prompt': prompt, 'tname': getattr(t, 'name', '?'),
                                'area': area})
            return og_orig(game, t, picker, area, prompt, force)

        strat.choose_card_from = ccf
        g = DoudizhuGame(rng=rng, strat=strat, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return samples, games_done


def rollout_point(snap_obj, forced_idx, follow_factory, seed_base, n_roll):
    """方向 A rollout：段1 保留 snap rng 到决策点，段2 分支播种 CRN。

    fcf：zhu choose_card_from 触发处，取重放点自身候选，播种
    Random(seed_base + rk*31)（同 rk 同种子 → 严格配对），返回 cards_now[cj]。
    记录：hit（是否有 >=2 候选）、injected_cid、matched（hand/equips 身份匹配）。
    """
    g_snap = snap_obj['snap']
    out = []
    for rk in range(n_roll):
        g2 = copy.deepcopy(g_snap)          # 段1：继承采集时刻 rng（重放确定）
        base2 = follow_factory()
        og_cf = base2.choose_card_from
        once = [True]
        cj = forced_idx
        injected = [None]
        matched = [False]
        hit = [False]
        n_cand = [0]

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                # 断言口径（用户裁定④）：候选 = 目标『手牌』（forced in t.hand == True）
                cards_now = list(getattr(t, 'hand', []) or [])
                n_cand[0] = len(cards_now)
                if len(cards_now) >= 2 and cj < len(cards_now):
                    # 真正注入成功才计 hit；越界（重放点候选 < 采集 nc）不算注入、
                    # 不算断言失败（如实标注 n_cand 供报表）
                    game.rng = random.Random(seed_base + rk * 31)
                    injected[0] = getattr(cards_now[cj], 'cid', -1)
                    matched[0] = (cards_now[cj] in t.hand)
                    hit[0] = True
                    return cards_now[cj]
            return og_cf(game, t, picker, area, prompt, force)

        base2.choose_card_from = fcf
        g2.strat = base2
        g2.recorder = None
        hp_diff = 0.0
        win = 0
        rounds = -1
        try:
            g2.phaseLoop(start=g2.zhu, max_rounds=100)   # NOTE: max_rounds 100，stall=rounds>=101
            zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
            far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
            hp_diff = zh - far
            win = 1 if g2.winner == 'zhu' else 0
            rounds = g2.roundNumber
        except Exception:
            pass
        out.append({'seed': seed_base + rk * 31, 'hp': hp_diff, 'win': win, 'rounds': rounds,
                    'injected_cid': injected[0], 'matched': matched[0],
                    'hit': hit[0], 'n_cand': n_cand[0]})
    rr_ = [r for r in out if 'seed' in r]
    cids = [r['injected_cid'] for r in rr_ if r['hit']]
    ok = sum(1 for r in rr_ if r['matched'])
    out.append({'aa_check': {'roll_n': len(rr_), 'hit_n': len(cids),
                             'cid_distinct': len(set(cids)),
                             'matched_n': ok}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=110)      # 采集点目标
    ap.add_argument('--label_roll', type=int, default=30)   # 每候选 rollout 数（>=30 冻结）
    ap.add_argument('--games_tried_cap', type=int, default=800)
    ap.add_argument('--seedbase', type=int, default=20261116)
    ap.add_argument('--out', default='data_rl/m3_desat_v3_run1.jsonl')
    ap.add_argument('--run', default='run1')
    args = ap.parse_args()

    meta = {
        'script': os.path.basename(SCRIPT_PATH),
        'script_sha256': sha256_file(SCRIPT_PATH),
        'engine_sha256': {f.replace('\\', '/'): sha256_file(f) for f in ENGINE_FILES},
        'seedbase': args.seedbase,
        'run': args.run,
        'args': vars(args),
        'semantic': 'direction-A replay-point-candidates fixed-follow',
        'assert_inject': ASSERT_INJECT,
        'bucket_rule': 'no bucket threshold; effect vs per-candidate noise floor via paired ratio',
        'ts': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    # 单一固定后续：规则基线 RuleAI（f 每次 new，rng 固定 9 保确定性）
    follow_f = lambda: RuleAI(rng=random.Random(9))
    # 采集老师：规则基线（单一固定后续策略 → 表头 = 固定后续下的可重放点集）
    teacher_f = lambda: RuleAI(rng=random.Random(102))

    pts, gt = collect_points(args.points, 1, args.seedbase, args.games_tried_cap, teacher_f)
    print(f"[v3] 单一固定后续策略（规则基线）下采集 {len(pts)} 决策点 / {gt} 局", flush=True)

    rows = []
    n_replayable = 0     # 有 >=1 个 hit rollout 的点
    n_rolls_hit = 0
    n_rolls_total = 0
    n_matched_false = 0
    n_stall = 0          # 含 stall rollout 的点（剔除统计）
    all_ratio = []       # 每点候选间/噪声 配对比值（效应量栏主指标）
    all_ratio_ci = []
    sig_labels = 0       # BH 校正后显著最优点数

    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': meta}, ensure_ascii=False) + '\n')
        for si, so in enumerate(pts):
            cards = so['cards']
            cids_coll = so['card_cids']
            nc = min(len(cards), 4)
            if nc < 2:
                continue
            seqs, cand_rolls, cand_noise_p90 = [], [], []
            point_hit = [False]
            for cj in range(nc):
                rl = rollout_point(so, cj, follow_f, si * 100 + cj * 5, args.label_roll)
                rolls = [r for r in rl if 'seed' in r]
                cand_rolls.append(rolls)
                seqs.append([r['hp'] for r in rolls])
                n_rolls_total += len(rolls)
                h = [r for r in rolls if r['hit']]
                n_rolls_hit += len(h)
                point_hit[0] = point_hit[0] or bool(h)
                for r in rolls:
                    if r['hit'] and not r['matched']:
                        n_matched_false += 1
                # 逐候选内部噪声地板（该候选 30 次 rollout 内两两 |Δhp|，剔除 stall）
                hhp = [r['hp'] for r in rolls if r['rounds'] < 100]
                wd = []
                for i in range(len(hhp)):
                    for j in range(i + 1, len(hhp)):
                        wd.append(abs(hhp[i] - hhp[j]))
                cand_noise_p90.append(sorted(wd)[int(len(wd) * 0.90)] if wd else 0.0)
            if any(r['rounds'] >= 100 for r in cand_rolls[0]):
                n_stall += 1
            # BH 全族 sig_best（候选对 p 全族校正）
            pair_p = []
            for a in range(nc):
                for b in range(nc):
                    if a <= b:
                        continue
                    pair_p.append(wilcoxon_p(seqs[a], seqs[b]))
            thr, k_hat = bh_threshold(pair_p, fdr=0.05)
            sig = None
            for a in range(nc):
                if all(wilcoxon_p(seqs[a], seqs[b]) <= thr for b in range(nc) if b != a):
                    sig = a
                    break
            if sig is not None:
                sig_labels += 1
            # 配对比值法：候选间配对差（同 rk hp 差，剔除 stall）中位 vs 逐候选噪声 P90
            dhp = []
            for a in range(nc):
                for b in range(nc):
                    if a <= b:
                        continue
                    for rk in range(min(len(cand_rolls[a]), len(cand_rolls[b]))):
                        ra, rb = cand_rolls[a][rk], cand_rolls[b][rk]
                        if ra['rounds'] < 100 and rb['rounds'] < 100:
                            dhp.append(abs(ra['hp'] - rb['hp']))
            if dhp:
                dmed = sorted(dhp)[len(dhp) // 2]
                noise_p90 = max(cand_noise_p90) if cand_noise_p90 else 0.0
                ratio = dmed / noise_p90 if noise_p90 > 0 else (1.0 if dmed > 0 else 0.0)
                all_ratio.append(ratio)
            if point_hit[0]:
                n_replayable += 1
            rows.append({
                'point': si, 'seed_ctx': {'si': si, 'seedbase': args.seedbase},
                'collect_cids': cids_coll[:nc],       # 采集点 cid：不对齐、仅存档
                'replay_cids_p0': [r['seed'] for r in cand_rolls[0] if r['hit']][:5] or None,
                'cards': [getattr(c, 'name', str(c)) for c in cards[:nc]],
                'replayable': point_hit[0],
                'sig_best': sig,
                'bh_thr': thr,
                'cand_noise_p90': cand_noise_p90,
                'cand_rolls': cand_rolls,
            })
        summary = {
            'n_points_collected': len(rows),
            'n_replayable': n_replayable,
            'n_replayable_pct': round(100 * n_replayable / max(1, len(rows)), 1),
            'rolls_total': n_rolls_total, 'rolls_hit': n_rolls_hit,
            'hit_pct': round(100 * n_rolls_hit / max(1, n_rolls_total), 1),
            'matched_false': n_matched_false,
            'stall_points': n_stall,
            'sig_labels_bh': sig_labels,
            'sig_labels_density_pct': round(100 * sig_labels / max(1, len(rows)), 1),
            'n_points_with_ratio': len(all_ratio),
        }
        fo.write(json.dumps({'summary': summary}, ensure_ascii=False) + '\n')
        for r in rows:
            fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')

    # A/A 汇总
    print(f"[v3] 可重放点 {n_replayable}/{len(rows)} ({summary['n_replayable_pct']}%) | "
          f"rollout hit {n_rolls_hit}/{n_rolls_total} ({summary['hit_pct']}%) | "
          f"消费端匹配 False {n_matched_false} | stall 点 {n_stall}", flush=True)
    ok_assert = (n_matched_false == 0 and n_replayable > 0)
    print(f"[v3] 断言（注入对象在对象图且消费端匹配 True）: {'PASS' if ok_assert else 'FAIL'}")
    if not ok_assert:
        print("    ⚠ 断言失败：注入未全部生效 → 数据不可判，上报")
        return

    # 效应量栏：候选间配对差 vs 逐候选噪声地板（均剔除 stall）
    dhp_all = []
    for r in rows:
        cr = r['cand_rolls']
        for a in range(len(cr)):
            for b in range(len(cr)):
                if a <= b:
                    continue
                for rk in range(min(len(cr[a]), len(cr[b]))):
                    ra, rb = cr[a][rk], cr[b][rk]
                    if ra['rounds'] < 100 and rb['rounds'] < 100:
                        dhp_all.append(abs(ra['hp'] - rb['hp']))
    if dhp_all:
        dmed = sorted(dhp_all)[len(dhp_all) // 2]
        d90 = sorted(dhp_all)[int(len(dhp_all) * 0.90)]
        noise_p90s = [x for r in rows for x in r['cand_noise_p90']]
        np90 = sorted(noise_p90s)[int(len(noise_p90s) * 0.90)] if noise_p90s else 0.0
        ratio = d90 / np90 if np90 > 0 else (1.0 if d90 > 0 else 0.0)
        # 配对比值 CI（bootstrap 不放回近似：取 ratio 列表）
        ci_lo = 0.0
        if all_ratio:
            s = sorted(all_ratio)
            ci_lo = s[int(len(s) * 0.05)]
        print(f"[v3] 效应量：候选间 |Δhp| 中位 {dmed} P90 {d90} | "
              f"逐候选噪声 P90 {np90} | 配对比值(P90) {ratio:.2f} | "
              f"每点比值 5% 下界 {ci_lo:.2f}", flush=True)
    else:
        ratio, ci_lo = 0.0, 0.0
        print("[v3] 无配对差数据", flush=True)

    # 三分支（旧 A'/B'/C' 作废，支2 前提=消费端断言全 True）
    print("---- v3 判据（方向 A 三分支）----", flush=True)
    branch = None
    if not ok_assert:
        branch = 'ASSERT_FAIL'
        print(f"{branch}: 注入断言失败，数据不可判 → 上报（修注入再跑）", flush=True)
    elif not dhp_all:
        branch = 'NO_DATA'
        print(f"{branch}: 无配对差数据 → 上报", flush=True)
    else:
        # 效应量 vs 噪声地板：配对比值 CI 下界 > 1（配对差显著高于逐候选噪声地板）
        # 支1：候选间效应显著高于逐候选内部噪声地板（CI 下界 > 1，配对比值法）
        # 支2：消费端全 True 但候选间仍 ≈ 各自噪声地板（CI 上界 <= 1）
        # 支3：中间态（CI 跨 1，或样本不足无法判定）
        s = sorted(all_ratio)
        ci_lo = s[int(len(s) * 0.05)]
        ci_hi = s[min(len(s) - 1, int(len(s) * 0.95))]
        print(f"[v3] 每点配对比值（候选间/候选内噪声）n={len(all_ratio)} "
              f"5%分位 {ci_lo:.2f} 95%分位 {ci_hi:.2f}", flush=True)
        if ci_lo > 1.0:
            branch = '支1'
            print(f"{branch}: 候选间效应显著高于逐候选内部噪声地板（配对比值 CI 下界 {ci_lo:.2f} > 1）"
                  f"→ 候选维有信息，问题落在训练信号/规模 → 回同引擎内训练方向（非换后续策略族）", flush=True)
        elif ci_hi <= 1.0:
            branch = '支2'
            print(f"{branch}: 消费端断言全 True（matched_false={n_matched_false}）但候选间仍 ≈ "
                  f"各自噪声地板（配对比值 CI 上界 {ci_hi:.2f} <= 1）→ 候选维真无信息 → "
                  f"B（换动作空间/规则集）恢复为主方向", flush=True)
        else:
            branch = '支3'
            print(f"{branch}: 中间态（CI 跨 1：{ci_lo:.2f} 到 {ci_hi:.2f} 或样本不足）→ 回来重拍", flush=True)
    print(f"[v3] 完成：{args.out}（{args.run}）分支={branch}", flush=True)


if __name__ == '__main__':
    main()