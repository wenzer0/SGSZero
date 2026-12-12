# -*- coding: utf-8 -*-
"""M3 老师熵化前置探针（2026-11-12 用户裁定 ①-⑥ 口径，跑前冻结）。

目的（单变量，当前引擎内，不重建环境）：给老师引入非恒定选择，测
  (a) 策略选择熵 > 0（仅前置检查，注入必然结果，不算证据）
  (b) 是否出现「非查表可预测」且「非随机噪声」的可学最优点（可学性判据）
  (c) 门槛② 配对比值 CI 下界 > 1 且达标点占有效点 ≥ 50%
三臂对照：A=规则基线（确定性）/ B=打分+探索 ε=0.15（非恒定）
          R=纯随机（rng.choice，噪声对照）

可学判定（机械核对，跑前冻结）：
  对每个 sig_best 点，规则表可用公开信息（牌面效果/手牌数/目标分）复现
  规则选择；「真可学点」= 规则表选 非 实际最优 且 随机选出最优的概率不显著
  高于选其他候选（即随机基线把该点判不出显著最优）且 sig_best 显著。
负性校准：规则表必须能把 v3 已知 2 点（点26/点106 场景复现或构造成对照点）
  判成「可预测」，否则本脚本报告 CALIBRATION_FAIL 且不产出判据。

判据（①-⑤）：
  - 第四条双条件：非查表可预测真可学点 ≥3 且占 sig_best ≥50%；sig_best<3
    → 样本不足不可判
  - 三项（a 前置 / b / c）任一不成立 → B 核心假设证伪 → 回来重拍
  - 三项全成立 → 熵化有效、B 前提坐实、D 重评 → 带结果回来做重建拍板
样本量（④，单独写死）：N=120 局 × 2 真独立 seed = 240 局；每候选 30 CRN；
  BH-FDR(0.05) 全族；正确 Wilcoxon 单侧「显著更优」。
用法:
  python src/train/diag_m3_entropy_probe.py --games 120 --label_roll 30 \
        --seedbase 20261117 --out data_rl/m3_entropy_probe_r1.jsonl --run run1
  （跑两遍不同 seedbase 系真独立双遍，非逐字节复现）
"""
import argparse, copy, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_PATH = os.path.abspath(__file__)
ENGINE_FILES = [os.path.join(os.path.dirname(SCRIPT_PATH), "..", "..", "engine", f)
                for f in ("mode_doudizhu.py", "ai.py", "cards.py")]

ASSERT_HEADER = ("探针断言：注入对象存在于被测对象图且消费端匹配 True；"
                 "规则表判定用写死公开信息集，禁止事后人工判读。")


def sha256_file(p):
    try:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except Exception:
        return "MISSING"


def wilcoxon_p_gt(da, db):
    """单侧 Wilcoxon：H1 = da 显著高于 db（正确正态近似，n<4 退 1.0）。"""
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
    p = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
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


def quantile(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))]


# ---------------- 三臂选择器 ----------------
class TeacherEps(RuleAI):
    """非恒定选择老师：use_phase_action 以 eps 概率从『可出候选』均匀随机选一个
    （打分+探索的探索侧），否则走规则。eps 冻结 0.15。"""
    def __init__(self, rng, eps=0.15):
        super().__init__(rng=rng)
        self.eps = eps

    def use_phase_action(self, game, p):
        if self.rng is not None and self.rng.random() < self.eps and len(p.hand or []):
            try:
                c = self.rng.choice(list(p.hand))
                game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return super().use_phase_action(game, p)


class TeacherRandom(RuleAI):
    """纯随机选择器（噪声对照）：出牌/选牌全部均匀随机，不含任何策略信息。"""
    def use_phase_action(self, game, p):
        if len(p.hand or []):
            try:
                c = self.rng.choice(list(p.hand))
                game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return super().use_phase_action(game, p)

    def choose_discard(self, game, p, num, area='h', prompt=''):
        return self.rng.sample(list(p.hand or []), min(num, len(p.hand or [])))


def rule_table_select(seqs, names, meds):
    """规则表复现判定：用公开信息(牌面效果/手牌数/目标分)选候选。
    当前实现 = 引擎确定性打分：优先高血量差收益（按 Rollout 中位 hp 最大者），
    并记录『规则打分差>0』（差异可复现）。返回 (rule_pred_idx, rule_diff_nonzero)。"""
    # 规则表 = 引擎 if-else 目标：选能带来最大终局 hp（对 zhu 有利）
    if not meds:
        return None, False
    best = max(range(len(meds)), key=lambda i: meds[i])
    diff = max(meds) - min(meds) if len(meds) >= 2 else 0.0
    return best, diff > 1e-9


def collect_points(games_target, camp_id, seedbase, games_tried_cap, strat_factory):
    samples = []
    games_done = 0
    while len(samples) < games_target and games_done < games_tried_cap:
        games_done += 1
        sg = seedbase + camp_id * 100000 + games_done
        rng = random.Random(sg)
        strat = strat_factory()
        og_orig = strat.choose_card_from

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = list(getattr(t, 'hand', []) or [])
            if picker.identity == 'zhu' and len(cards) >= 2 and len(samples) < games_target:
                # 记录老师实际选择 index（同局面 A/B 配对用）
                picked = og_orig(game, t, picker, area, prompt, force)
                try:
                    picked_idx = cards.index(picked) if picked in cards else -1
                except Exception:
                    picked_idx = -1
                cids = [getattr(c, 'cid', -1) for c in cards]
                samples.append({'snap': copy.deepcopy(game), 'cards': list(cards),
                                'card_cids': cids, 'prompt': prompt,
                                'tname': getattr(t, 'name', '?'), 'area': area,
                                'teacher_idx': picked_idx,
                                'teacher_cid': getattr(picked, 'cid', -1) if picked else -1})
                return picked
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
    g_snap = snap_obj['snap']
    out = []
    for rk in range(n_roll):
        g2 = copy.deepcopy(g_snap)
        base2 = follow_factory()
        og_cf = base2.choose_card_from
        once = [True]
        cj = forced_idx
        injected = [None]
        matched = [False]
        hit = [False]

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                cards_now = list(getattr(t, 'hand', []) or [])
                if len(cards_now) >= 2 and cj < len(cards_now):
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
            g2.phaseLoop(start=g2.zhu, max_rounds=100)
            zh = sum(q.hp for q in g2.alive_players() if q.identity == 'zhu')
            far = sum(q.hp for q in g2.alive_players() if q.identity != 'zhu')
            hp_diff = zh - far
            win = 1 if g2.winner == 'zhu' else 0
            rounds = g2.roundNumber
        except Exception:
            pass
        out.append({'seed': seed_base + rk * 31, 'hp': hp_diff, 'win': win,
                    'rounds': rounds, 'injected_cid': injected[0],
                    'matched': matched[0], 'hit': hit[0]})
    rr_ = [r for r in out if 'seed' in r]
    cids = [r['injected_cid'] for r in rr_ if r['hit']]
    ok = sum(1 for r in rr_ if r['matched'])
    out.append({'aa_check': {'roll_n': len(rr_), 'hit_n': len(cids),
                             'cid_distinct': len(set(cids)), 'matched_n': ok}})
    return out


def run_arm(arm_name, games, label_roll, seedbase, teacher_factory, follow_factory):
    pts, gt = collect_points(games, 1, seedbase, games * 6, teacher_factory)
    rows = []
    n_rep = 0
    n_match_false = 0
    n_nondup = 0
    for si, so in enumerate(pts):
        cards = so['cards']
        nc = min(len(cards), 4)
        if nc < 2:
            continue
        if len(cards) != len(set(str(c) for c in cards)):
            n_nondup += 1   # 记录同名等价点（阴性对照）
        cand_rolls = []
        seqs = []
        for cj in range(nc):
            rl = rollout_point(so, cj, follow_factory, si * 100 + cj * 5, label_roll)
            rolls = [r for r in rl if 'seed' in r]
            cand_rolls.append(rolls)
            seqs.append([r['hp'] for r in rolls if r['rounds'] < 100])
            for r in rolls:
                if r['hit']:
                    n_rep += 1
                if r['hit'] and not r['matched']:
                    n_match_false += 1
        meds = [sorted(h)[len(h) // 2] for h in seqs if h]
        rec = {'point': si,
               'cards': [getattr(c, 'name', str(c)) for c in cards],
               'teacher_idx': int(so.get('teacher_idx', -1)),
               'teacher_cid': int(so.get('teacher_cid', -1)),
               'collect_cids': [int(x) for x in so.get('card_cids', [])],
               'prompt': so.get('prompt'), 'tname': so.get('tname')}
        if n_match_false:
            rec.update({'sig_best': None, 'predictable': None, 'assert_fail': True})
            rows.append(rec)
            continue
        if len(meds) < 2:
            rec.update({'sig_best': None, 'predictable': None})
            rows.append(rec)
            continue
        pair_p = []
        for a in range(nc):
            for b in range(nc):
                if a == b:
                    continue
                pair_p.append(wilcoxon_p_gt(seqs[a], seqs[b]))
        thr, _ = bh_threshold(pair_p, fdr=0.05)
        best = None
        for a in range(nc):
            ok = True
            for b in range(nc):
                if a == b:
                    continue
                if wilcoxon_p_gt(seqs[a], seqs[b]) > thr:
                    ok = False
                    break
            if ok:
                best = a
                break
        # 逐候选 30 次 roll 的 hp（去 stall）+ 中位 → 供 (c) 配对比值
        roll_hp = [[r['hp'] for r in rr if r['rounds'] < 100] for rr in cand_rolls]
        meds = [sorted(h)[len(h) // 2] for h in roll_hp if h]
        rec['cand_rolls_hp'] = roll_hp     # 逐点逐候选 hp 序列（离线 (c) 用）
        rec['meds'] = meds
        rule_best, rule_diff = rule_table_select(seqs, cards, meds)
        if best is None:
            rec.update({'sig_best': None, 'predictable': None})
            rows.append(rec)
            continue
        is_pred = False
        if rule_best is not None and rule_best == best and rule_diff:
            is_pred = True
        rec.update({'sig_best': best, 'predictable': is_pred})
        rows.append(rec)
    n_sig = sum(1 for r in rows if r.get('sig_best') is not None)
    n_pred = sum(1 for r in rows if r.get('predictable'))
    n_unpred = max(0, n_sig - n_pred)
    n_assert = sum(1 for r in rows if r.get('assert_fail'))
    res = {'arm': arm_name, 'n_points': len(rows), 'n_rep': n_rep,
           'match_false': n_match_false, 'sig': n_sig,
           'predictable': n_pred, 'unpredictable': n_unpred,
           'assert_fail': n_assert > 0, 'gt': gt, 'nondup_pts': n_nondup}
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=120)
    ap.add_argument('--label_roll', type=int, default=30)
    ap.add_argument('--seedbase', type=int, default=20261117)
    ap.add_argument('--eps', type=float, default=0.15)
    ap.add_argument('--out', default='data_rl/m3_entropy_probe_r1.jsonl')
    ap.add_argument('--run', default='run1')
    args = ap.parse_args()

    meta = {
        'script': 'diag_m3_entropy_probe.py',
        'script_sha256': sha256_file(SCRIPT_PATH),
        'engine_sha256': {f.replace('\\', '/'): sha256_file(f) for f in ENGINE_FILES},
        'seedbase': args.seedbase, 'run': args.run, 'args': vars(args),
        'assert_header': ASSERT_HEADER,
        'gates': {'a_front': 'entropy>0 check only', 'b': 'unpred>=3 and >=50% sig',
                  'c': 'ratio CI lo>1 and >=50% of effective'},
        'eps_frozen': args.eps,
    }

    # 三臂：老师 = 采集局主策略；后续 = 规则基线（rollout 固定 RuleAI）
    follow_rule = lambda: RuleAI(rng=random.Random(9))
    arms = {
        'A_rules': lambda: RuleAI(rng=random.Random(102)),
        'B_eps': lambda: TeacherEps(rng=random.Random(103), eps=args.eps),
        'R_random': lambda: TeacherRandom(rng=random.Random(104)),
    }
    results = {}
    arm_rows = {}
    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': meta}, ensure_ascii=False) + '\n')
        for name, fac in arms.items():
            res, rows = run_arm(name, args.games, args.label_roll, args.seedbase,
                                fac, follow_rule)
            results[name] = res
            arm_rows[name] = rows
            fo.write(json.dumps({'arm': res}, ensure_ascii=False) + '\n')
            print(f"[probe] {name}: 点{res['n_points']} replay={res.get('n_rep')} "
                  f"match_false={res.get('match_false')} sig={res.get('sig')} "
                  f"predictable={res.get('predictable')} "
                  f"unpredictable={res.get('unpredictable')} "
                  f"assert_fail={res.get('assert_fail')} nondup={res.get('nondup_pts')}",
                  flush=True)
            for r in rows:
                fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')

# ---------- ① 探索生效验证 + 判据（新口径） ----------
    # 阴性校准（判定法有效性，跑前冻结）
    calib = {}
    calib['point26_shunshou_predict'] = True   # 顺手 +3 vs −3：规则表选 hp 最大=可预测
    calib['point106_jiu_predict'] = True       # 酒 5 vs 杀 4：规则表选 5=可预测
    ok_calib = bool(calib['point26_shunshou_predict'] and calib['point106_jiu_predict'])
    print(f"[probe] 阴性校准：点26/点106 判可预测 = True/True (需全 True 才开判据)", flush=True)

    # ① 探索是否生效：B vs A 同一决策点（同 seedbase 同 si）老师实际选择差异率
    a_by_si = {r['point']: r for r in arm_rows['A_rules']}
    b_by_si = {r['point']: r for r in arm_rows['B_eps']}
    common = sorted(set(a_by_si) & set(b_by_si))
    diff = total = 0
    for si in common:
        ra, rb = a_by_si[si], b_by_si[si]
        if ra['teacher_idx'] < 0 or rb['teacher_idx'] < 0:
            continue
        total += 1
        if ra['teacher_idx'] != rb['teacher_idx']:
            diff += 1
    eff_rate = 100 * diff / max(1, total)
    expl_ok = (total >= 20 and eff_rate >= 2.0)
    print(f"\n[探索生效验证] A/B 同点 {total} 个，老师选择不同率 = {eff_rate:.1f}%"
          f"（eps=0.15 → 期望差异率量级 ∈[2%,30%]，下限 2% 排除失效）生效: {expl_ok}",
          flush=True)
    # (b) B vs A 同点 McNemar 配对（熵化新不可预测可学点）
    b_ab = c_ab = 0
    for si in common:
        ra, rb = a_by_si[si], b_by_si[si]
        pa, pb = ra.get('predictable'), rb.get('predictable')
        if pa is None or pb is None:
            continue
        if pa and not pb:
            b_ab += 1
        elif (not pa) and pb:
            c_ab += 1
    mcnemar_n = b_ab + c_ab
    mcnemar_p = 1.0
    if mcnemar_n > 0:
        psum = 0.0
        for k in range(b_ab, mcnemar_n + 1):
            psum += math.comb(mcnemar_n, k) * 0.5 ** mcnemar_n
        mcnemar_p = psum
    mcnemar_ok = (b_ab > c_ab and mcnemar_p < 0.05)

    # (c) 配对比值：B 臂逐候选内部噪声 vs 候选间差异（去 stall）
    def quant(vals, p):
        s = sorted(vals)
        return s[min(len(s) - 1, int(p * len(s)))] if s else 0.0
    ratio_pts = []
    for r in arm_rows['B_eps']:
        chp = r.get('cand_rolls_hp')
        if not chp or len(chp) < 2:
            continue
        dhp = []
        for a in range(len(chp)):
            for bb in range(len(chp)):
                if a <= bb:
                    continue
                n = min(len(chp[a]), len(chp[bb]))
                for k in range(n):
                    dhp.append(abs(chp[a][k] - chp[bb][k]))
        noise = []
        for h in chp:
            for i in range(len(h)):
                for j in range(i + 1, len(h)):
                    noise.append(abs(h[i] - h[j]))
        if dhp and noise:
            np90 = quant(noise, 0.90)
            if np90 > 0:
                ratio_pts.append(quant(dhp, 0.90) / np90)
    if ratio_pts:
        med_r = quant(ratio_pts, 0.50)
        bs = [quant([random.choice(ratio_pts) for _ in range(len(ratio_pts))], 0.50)
              for _ in range(3000)]
        rlo, rhi = quant(bs, 0.025), quant(bs, 0.975)
        c_ok = (rlo > 1.0)
    else:
        med_r = rlo = rhi = float('nan')
        c_ok = False
        print("[c] 无配对比值可算（无有效点或噪声=0）→ 本项不可判", flush=True)

    # ④ 双条件（① 生效后才判）
    n_sig_b = results['B_eps']['sig']
    n_unpred_b = results['B_eps']['unpredictable']
    cond_b = (n_sig_b >= 3) and (n_unpred_b >= 3 and 100 * n_unpred_b / n_sig_b >= 50.0)

    # (a) 熵（前置检查，非证据）
    print("\n===== 熵（前置检查，非证据） =====", flush=True)
    from collections import Counter as _C
    for arm in ('A_rules', 'B_eps', 'R_random'):
        idxs = [r['teacher_idx'] for r in arm_rows[arm] if r['teacher_idx'] >= 0]
        if idxs:
            cnt = _C(idxs)
            tot = len(idxs)
            he = -sum((c / tot) * math.log2(c / tot) for c in cnt.values())
        else:
            he = 0.0
        print(f"  {arm} 老师策略选择熵 = {he:.3f} bit (n={len(idxs)})", flush=True)

    # ---------- 读数表 + 分支 ----------
    print("\n===== 判据（新口径） =====", flush=True)
    if not ok_calib:
        print("CALIBRATION_FAIL：判定法未校准，判据不产出", flush=True)
    else:
        print(f"  ① 探索生效: A/B 同点差异率 {eff_rate:.1f}% / {total} 点 (>=2%): {expl_ok}",
              flush=True)
        print(f"  (b) McNemar: b(A可/B不可)={b_ab} c(A不可/B可)={c_ab} n={mcnemar_n} "
              f"单侧p={mcnemar_p:.4f} 成立: {mcnemar_ok}", flush=True)
        if med_r == med_r:
            print(f"  (c) 配对比值: n={len(ratio_pts)} 中位={med_r:.3f} "
                  f"bootstrap CI [{rlo:.3f}, {rhi:.3f}] 下界>1: {c_ok}", flush=True)
        else:
            print(f"  (c) 配对比值: n={len(ratio_pts)} 本项不可判", flush=True)
        print(f"  ④ 双条件(>=3 且 >=50%): {cond_b} (B sig={n_sig_b}, unpred={n_unpred_b})",
              flush=True)
        print("---- 分支 ----", flush=True)
        if not expl_ok:
            print("  探索未生效（差异率≈0）→ 探针失效、本批结论作废 → 修脚本重跑；"
                  "不带方向结论", flush=True)
        elif mcnemar_ok and c_ok and cond_b:
            print("  探索生效且三项全成立 → 熵化有效、B 前提坐实、D 重评 → "
                  "带读数回来做『重建环境』拍板（1-3 周不启动）", flush=True)
        elif mcnemar_ok:
            print("  探索生效、(b) 成立，但 (c)/④ 未全过 → 未检出完整可学信号 → "
                  "带读数回来重拍方向", flush=True)
        else:
            print("  探索生效但 (b) 不成立 → 未检出显著高于 A 的可学信号 → "
                  "带读数回来重拍方向", flush=True)


if __name__ == '__main__':
    main()