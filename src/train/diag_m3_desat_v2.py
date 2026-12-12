# -*- coding: utf-8 -*-
"""M3 去饱和 v2（2026-11-11 用户最终裁定）：可复现 + 全点标签 + 匹配档 + 双遍校验。

相对 v1(desat) 的硬改动：
1. 固定整数种子链（禁用 hash(str)——v1 用 hash(name) 致每进程随机不可复现）
2. 逐点数据全量落盘 jsonl：决策点 id / 候选 / CRN 配对 / 终局血量差 /
   到胜利回合数 / 剩余手牌 / 二元胜负 / 标签判定
3. 标签判定在全部决策点上做（v1 只在二元中间桶内做）→ 全点 k 可数
4. 新增匹配档：沿 follow 强度轴扫描，选整体主胜率最接近 0.5 的档
   （FollowMix(p)：p 概率贪心、1-p 概率规则基线）——原三档保留作对照
5. 连续量桶界跑前冻结：主桶界 = pick0 候选 hp_diff 中位 |m|<=1（绝对阈值）；
   辅助桶界 = 33%/67% 分位法（预先声明，非跑后调）
6. 跑两遍（--run run1/run2），逐点数据须完全一致（确定性校验）
7. 落盘 meta：脚本 sha256、引擎文件 sha256、seedbase、args

判据（用户冻结）：
  A'：任一档连续量中间桶 >=25% 且 桶内标签覆盖率 >=20% → 伪稀缺，聚焦验证
  B'：所有档连续量中间桶 <10% → 判据 B 真正成立，收口（三重限定措辞）
  C'：10-25% 或中间桶上去了但标签 0 → 回来拍板
  静态推演：全点 k<=5 时 A' 数学出局（需 N_mid>=28 且 k>=0.2*N_mid>=6），
            复跑仅用于区分 B'/C'，不跳过复跑

用法:
  python src/train/diag_m3_desat_v2.py --games 110 --pick_roll 10 --label_roll 30 \
        --sweep_games 20 --sweep_p 0.20 --out data_rl/m3_desat_v2_run1.jsonl --run run1
  python src/train/diag_m3_desat_v2.py ... --out ..._run2.jsonl --run run2
  （两遍相同参数，仅 run 与 out 不同；然后 compare 校验一致）
"""
import argparse, copy, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_PATH = os.path.abspath(__file__)
ENGINE_FILES = [os.path.join(os.path.dirname(SCRIPT_PATH), "..", "..", "engine", f)
                for f in ("mode_doudizhu.py", "ai.py")]


def sha256_file(p):
    if not os.path.exists(p):
        return "MISSING"
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def wilcoxon_p(da, db):
    """正确 Wilcoxon 符号秩双侧 p（正态近似）：剔除 0 差、n<5 退 1.0、
    p = 2*(1-Phi(|z|))。2026-11-11 第 0 步：禁用旧 max(0.001,1-z*0.45)
    clamp 近似（曾把显著 p 全压到 0.001、BH 阈值撞 clamp 下限）。"""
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
    """BH-FDR：对完整 p 值族排序；返回 (threshold, k_hat)。threshold<=0 表示无发现。"""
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


def sig_best(seqs):
    """seqs: per-candidate metric lists（CRN 配对连续量）。返回显著最优 idx 或 None。"""
    nc = len(seqs)
    for a in range(nc):
        ok = True
        for b in range(nc):
            if a == b:
                continue
            if wilcoxon_p(seqs[a], seqs[b]) > 0.05:
                ok = False
                break
        if ok:
            return a
    return None


class RuleAIEps(RuleAI):
    """v1 W-weak 同款：use_phase_action 以 eps 概率随机出牌（实例 rng，可复现）。"""
    def __init__(self, rng, eps=0.5):
        super().__init__(rng=rng)
        self.eps = eps

    def use_phase_action(self, game, p):
        if self.rng is not None and self.rng.random() < self.eps and len(p.hand or []):
            c = self.rng.choice(list(p.hand))
            try:
                game.use_card(p, c, [])
                return True
            except Exception:
                pass
        return super().use_phase_action(game, p)


_GREEDY_PRIO = ['sha', 'tao', 'guohe', 'shunshou', 'juedou', 'nanman', 'wanjian',
                'wuzhong', 'wugu', 'wuxie', 'tiesuo', 'huogong', 'lebu', 'bingliang']


class GreedyFollow(RuleAI):
    """v1 S-strong 同款：贪心出牌后续（确定性，不依赖 rng）。"""
    def use_phase_action(self, game, p):
        hand = sorted(p.hand or [], key=lambda x: _GREEDY_PRIO.index(getattr(x, 'name', ''))
                      if getattr(x, 'name', '') in _GREEDY_PRIO else 99)
        for c in hand:
            try:
                if getattr(c, 'name', '') in _GREEDY_PRIO:
                    ok, _ = game.can_use(p, c, [], as_card=c) if hasattr(game, 'can_use') else (False, None)
                    if ok:
                        game.use_card(p, c, [])
                        return True
            except Exception:
                pass
        return super().use_phase_action(game, p)


class FollowMix(RuleAI):
    """匹配档 follow：p 概率走 GreedyFollow，1-p 走规则基线。用实例 rng，可复现。"""
    def __init__(self, rng, p=0.5):
        super().__init__(rng=rng)
        self.p = p
        self.greedy = GreedyFollow(rng=rng)

    def use_phase_action(self, game, p_):
        if self.rng is not None and self.rng.random() < self.p:
            return self.greedy.use_phase_action(game, p_)
        return super().use_phase_action(game, p_)


def collect_points(games_target, camp_id, seedbase, games_tried_cap, strat_factory):
    """采集决策点：每局新建策略实例（避免 rng 状态跨局耦合），hook(snap, picker, cards)。
    返回 (points, games_tried)。points 元素：{snap, cards, hand_names, card_cids}——
    card_cids 记录采集时候选牌 cid（A/A 稳定性校验：rollout 注入后 cid 必须一致）。"""
    samples = []
    games_done = 0
    while len(samples) < games_target and games_done < games_tried_cap:
        games_done += 1
        sg = seedbase + camp_id * 100000 + games_done
        rng = random.Random(sg)
        strat = strat_factory()
        og_orig = strat.choose_card_from

        def ccf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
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


def rollout_point(snap_obj, forced_idx, follow, seed_base, n_roll, exp_cid=None):
    """方向 A 反事实 rollout（2026-11-11 第 0 步三重修复后）。

    语义：采集点效果栈上下文在 deepcopy 中丢失（顺手指已打出、效果在栈上），
    重放不能「回到采集点那个效果」。正确语义 = 重放点自洽：
    - 段1：保留 snap 继承的 rng（不覆盖）→ 重放路径完全确定 → 每次 rollout
      到达同一个稳定决策点（跨 rk 候选一致）
    - 段2：fcf 在 zhu choose_card_from 触发处，取重放点自身候选 cards_now，
      播种 CRN 种子 Random(seed_base + rk*31)（同 rk 所有候选共享同一后续
      随机流 = 严格配对），force 返回 cards_now[cj]
    - A/A 校验 = 跨 rk 注入 cid 一致 + 消费端匹配 True（重放点自洽，非采集点）
    """
    g_snap = snap_obj['snap']
    base2_follow = follow
    out = []
    for rk in range(n_roll):
        g2 = copy.deepcopy(g_snap)          # 继承采集时刻 rng 状态（段1 确定性）
        base2 = base2_follow()
        og_cf = base2.choose_card_from
        once = [True]
        cj = forced_idx
        injected = [None]
        matched = [False]
        hit = [False]

        def fcf(game, t, picker, area='hejsx', prompt='', force=False):
            if once[0] and picker.identity == 'zhu':
                once[0] = False
                cards_now = t.getPosCards(area)
                if len(cards_now) >= 2:
                    hit[0] = True
                    if cj < len(cards_now):
                        # 段2：决策点分支 → 播种 CRN 配对种子（同 rk 同种子 = 严格配对）
                        game.rng = random.Random(seed_base + rk * 31)
                        injected[0] = getattr(cards_now[cj], 'cid', -1)
                        matched[0] = (cards_now[cj] in t.hand or
                                      any(cards_now[cj] is v for v in t.equips.values()))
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
        out.append({'seed': seed_base + rk * 31, 'hp': hp_diff, 'win': win, 'rounds': rounds,
                    'injected_cid': injected[0], 'matched': matched[0], 'hit': hit[0]})
    # A/A 校验汇总（重放点自洽）：跨 rk 注入 cid 一致 + 消费端匹配
    rr_ = [r for r in out if 'seed' in r]
    cids = [r['injected_cid'] for r in rr_ if r['hit']]
    n_hit = len(cids)
    cid_set = set(cids)
    ok = sum(1 for r in rr_ if r['matched'])
    out.append({'aa_check': {'roll_n': len(rr_), 'hit_n': n_hit,
                             'cid_distinct': len(cid_set),
                             'matched_n': ok}})
    return out


def estimate_winrate(points, follow, pick_roll):
    """快速估计整体主胜率：每点 pick0 做 pick_roll 次 rollout 取均值（快扫用）。"""
    w = 0.0
    n = 0
    for si, so in enumerate(points):
        rolls = rollout_point(so, 0, follow, si * 1000 + 7, pick_roll)
        rr = [r for r in rolls if 'seed' in r]
        w += sum(r['win'] for r in rr) / len(rr)
        n += 1
    return (w / n) if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=110)
    ap.add_argument('--pick_roll', type=int, default=10)
    ap.add_argument('--label_roll', type=int, default=30)
    ap.add_argument('--games_tried_cap', type=int, default=700)
    ap.add_argument('--sweep_games', type=int, default=20)
    ap.add_argument('--sweep_pick', type=int, default=5)
    ap.add_argument('--sweep_p', type=float, default=0.20)   # FollowMix p 扫描步进
    ap.add_argument('--seedbase', type=int, default=20261111)
    ap.add_argument('--out', default='data_rl/m3_desat_v2_run1.jsonl')
    ap.add_argument('--run', default='run1')
    args = ap.parse_args()

    hb_mid = 1.0      # 连续量主桶界：|hp_diff 中位| <= 1（跑前冻结，绝对阈值）
    pct_lo, pct_hi = 0.33, 0.67   # 辅助桶界：预先声明的 33%/67% 分位

    meta = {
        'script': os.path.basename(SCRIPT_PATH),
        'script_sha256': sha256_file(SCRIPT_PATH),
        'engine_sha256': {f.replace('\\', '/'): sha256_file(f) for f in ENGINE_FILES},
        'seedbase': args.seedbase,
        'run': args.run,
        'args': vars(args),
        'bucket_bound_abs': hb_mid,
        'bucket_bound_pct': [pct_lo, pct_hi],
        'ts': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    # ---------- 扫描匹配档（沿 follow 强度轴） ----------
    scan_res = {}
    print(f"[v2] 扫描匹配档：FollowMix p in 步进 {args.sweep_p}（{args.sweep_games} 局/档 ×快速）...")
    for pval in [round(x * args.sweep_p, 2) for x in range(1, 6)]:
        pts, gt = collect_points(20, 50, args.seedbase, args.sweep_games * 6,
                                 lambda: RuleAI(rng=random.Random(123)))
        f = lambda: FollowMix(rng=random.Random(991 + int(pval * 100)), p=pval)
        wr = estimate_winrate(pts, f, args.sweep_pick)
        scan_res[pval] = wr
        print(f"    FollowMix p={pval}: 整体主胜率 {wr if wr is None else round(wr, 3)}")
    cand = [p for p, w in scan_res.items() if w is not None and 0.4 <= w <= 0.6]
    if cand:
        m_p = min(cand, key=lambda p: abs(scan_res[p] - 0.5))
    else:
        m_p = min(scan_res, key=lambda p: abs((scan_res[p] or 0.99) - 0.5))
    meta['matched_p'] = m_p
    meta['scan'] = scan_res
    print(f"[v2] 匹配档选定 FollowMix p={m_p}（主胜率 {round(scan_res[m_p], 3)}，"
          f"{'落在 0.4-0.6' if 0.4 <= scan_res[m_p] <= 0.6 else '未落入-取最接近'}）")

    # ---------- 正式四档 ----------
    # 语义对齐 v1：teacher = 采集局主策略（谁在场上出牌），follow = rollout 后续策略。
    # W-weak：采集局老师 eps=0.5 随机化（同 v1 的 teacher 弱化）；rollout 后续固定规则
    # B-base：老师=规则，后续=规则
    # S-strong：老师=规则，后续=贪心敏感
    # M-matched：老师=规则，后续=FollowMix(p)（强度轴扫描选出，整体主胜率≈0.5）
    camps = [
        ('W-weak-eps0.5', 0,
         lambda: RuleAIEps(rng=random.Random(101), eps=0.5),
         lambda: RuleAI(rng=random.Random(9))),
        ('B-base', 1,
         lambda: RuleAI(rng=random.Random(102)),
         lambda: RuleAI(rng=random.Random(9))),
        ('S-strong-greedy', 2,
         lambda: RuleAI(rng=random.Random(103)),
         lambda: GreedyFollow(rng=random.Random(9))),
        (f'M-matched-p{m_p}', 3,
         lambda: RuleAI(rng=random.Random(104)),
         lambda mmp=m_p: FollowMix(rng=random.Random(994 + int(mmp * 100)), p=mmp)),
    ]

    total_k = 0
    all_points = []
    summary = {}
    aa_fail = 0   # 未命中（重放点无候选）rollout 计数
    aa_total = 0
    matched_false = 0  # 消费端匹配 False（注入仍未生效）计数
    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': meta}, ensure_ascii=False) + '\n')
        for name, cid, teacher_f, follow_f in camps:
            t0 = time.time()
            pts, gt = collect_points(args.games, cid, args.seedbase,
                                     args.games_tried_cap, teacher_f)
            print(f"[v2] {name}: 采集 {len(pts)} 点 / {gt} 局")
            buckets_bin = [0, 0, 0]
            hs = []          # pick0 hp_diff 中位（全点，用于辅助分位桶）
            rows = []
            k_camp = 0
            for si, so in enumerate(pts):
                snap, cards, hand_names = so['snap'], so['cards'], so['hand_names']
                cids = so['card_cids']
                nc = min(len(cards), 4)
                if nc < 2:
                    continue
                # pick0 分桶：主胜率（与 v1 同口径）
                pw = [r for r in rollout_point(so, 0, follow_f, si * 1000 + 7, args.pick_roll)
                      if 'seed' in r]
                bw = sum(r['win'] for r in pw) / len(pw)
                buck = 1 if 0.2 <= bw <= 0.8 else (0 if bw < 0.2 else 2)
                buckets_bin[buck] += 1
                hp0 = sorted(r['hp'] for r in pw)
                h0 = hp0[len(hp0) // 2] if hp0 else 0.0
                hs.append(h0)
                # 全点标签判定：每候选 CRN 配对，连续量（血量差）显著最优 + A/A 校验
                seqs = []
                cand_rolls = []
                cand_noise = []   # 逐候选内部噪声地板：同候选 30 次 rollout 内 |Δhp|
                for cj in range(nc):
                    rl = rollout_point(so, cj, follow_f, si * 100 + cj * 5, args.label_roll)
                    rolls = [r for r in rl if 'seed' in r]
                    cand_rolls.append(rolls)
                    seqs.append([r['hp'] for r in rolls])
                    # A/A 累积（重放点自洽：注入发生 + 消费端匹配）
                    for r in rolls:
                        aa_total += 1
                        if not r['hit']:
                            aa_fail += 1
                        if not r['matched']:
                            matched_false += 1
                    # 逐候选噪声地板：30 次 rollout 内部两两 |Δhp|
                    h = [r['hp'] for r in rolls if not (False)]
                    wd = []
                    for i in range(len(h)):
                        for j in range(i + 1, len(h)):
                            wd.append(abs(h[i] - h[j]))
                    cand_noise.append(sorted(wd))
                # sig_best：先全点候选对 p 收集 → BH 全族阈值 → sig_best 判显著最优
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
                    k_camp += 1
                rows.append({
                    'point': si, 'camp': name, 'camp_id': cid,
                    'seed_ctx': {'si': si, 'camp': cid, 'seedbase': args.seedbase},
                    'hand_names': hand_names,
                    'cards': [getattr(c, 'name', str(c)) for c in cards[:nc]],
                    'card_cids': cids[:nc],
                    'pick0_winrate': round(bw, 4),
                    'pick0_hp_med': round(h0, 2),
                    'buck_binary': buck,
                    'sig_best': sig,
                    'bh_threshold_point': thr,
                    'cand_noise_p90': [round(nz[int(len(nz) * 0.90)] if nz else 0, 2)
                                       for nz in cand_noise],
                    'cand_rolls': cand_rolls,   # [[{seed,hp,win,rounds,injected_cid,matched}...]]
                })
            # 连续量主桶（绝对阈值）在全部点判定
            n_abs_mid = sum(1 for r in rows if abs(r['pick0_hp_med']) <= hb_mid)
            n_abs_mid_label = sum(1 for r in rows if abs(r['pick0_hp_med']) <= hb_mid
                                  and r['sig_best'] is not None)
            # 辅助桶（33%/67% 分位，基于全点 pick0 hp 中位分布）
            if hs:
                hs_s = sorted(hs)
                q_lo = hs_s[max(0, int(len(hs_s) * pct_lo) - 1)]
                q_hi = hs_s[min(len(hs_s) - 1, int(len(hs_s) * pct_hi) - 1)]
            else:
                q_lo = q_hi = 0.0
            n_pct_mid = sum(1 for r in rows if q_lo <= r['pick0_hp_med'] <= q_hi)
            n_pct_mid_label = sum(1 for r in rows if q_lo <= r['pick0_hp_med'] <= q_hi
                                  and r['sig_best'] is not None)
            n_tot = len(rows)
            summ = {
                'n_points': n_tot, 'n_games': gt,
                'buck_binary': buckets_bin,
                'mid_bin_frac': round(100 * buckets_bin[1] / max(1, n_tot), 1),
                'k_label_total': k_camp,
                'abs_mid': round(100 * n_abs_mid / max(1, n_tot), 1),
                'abs_mid_label_cov': round(100 * n_abs_mid_label / max(1, n_abs_mid), 1)
                if n_abs_mid else 0.0,
                'pct33_67_lo': round(q_lo, 2), 'pct33_67_hi': round(q_hi, 2),
                'pct_mid': round(100 * n_pct_mid / max(1, n_tot), 1),
                'pct_mid_label_cov': round(100 * n_pct_mid_label / max(1, n_pct_mid), 1)
                if n_pct_mid else 0.0,
            }
            summary[name] = summ
            total_k += k_camp
            for r in rows:
                fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')
            print(f"    {name}: 二元桶 {buckets_bin} 中间 {summ['mid_bin_frac']}% | "
                  f"全点 k={k_camp} | 连续量|hp|<=1 中间 {summ['abs_mid']}% 覆盖 "
                  f"{summ['abs_mid_label_cov']}% | 33-67分位 中间 {summ['pct_mid']}% "
                  f"覆盖 {summ['pct_mid_label_cov']}% | {round(time.time()-t0, 1)}s")
        fo.write(json.dumps({'summary': summary, 'total_k': total_k,
                             'aa': {'total': aa_total, 'no_hit': aa_fail,
                                    'matched_false': matched_false}},
                            ensure_ascii=False) + '\n')

    print(f"[v2] 全点有标签点总数 k={total_k}")
    print(f"[v2] A/A 注入校验(重放点自洽): 总 rollout {aa_total} | 未命中(无候选) {aa_fail} "
          f"({100*aa_fail/max(1,aa_total):.1f}%) | 消费端匹配 False {matched_false} "
          f"({100*matched_false/max(1,aa_total):.1f}%)")
    if aa_fail > 0 or matched_false > 0:
        print("    ⚠ 注入未完全生效：cid 不一致或消费端 False → 上报，禁止直接判据")
    if total_k <= 5:
        print(f"    静态推演：k<=5 → A' 数学出局（需 k>=6），重跑仅用于区分 B'/C'")
    # 判据
    any_a = any(v['abs_mid'] >= 25 and v['abs_mid_label_cov'] >= 20 for v in summary.values())
    all_b = all(v['abs_mid'] < 10 for v in summary.values())
    mid_10_25 = any(10 <= v['abs_mid'] < 25 for v in summary.values())
    mid_ok_label0 = any(v['abs_mid'] >= 25 and v['abs_mid_label_cov'] == 0
                        for v in summary.values())
    print("---- v2 判据 ----")
    if any_a:
        print("A' 命中：存在档 连续量中间桶>=25% 且 覆盖率>=20% → 伪稀缺，聚焦验证")
    elif all_b:
        print("B' 命中：所有档 连续量中间桶 <10% → 收口（三重限定措辞）")
    elif mid_10_25 or mid_ok_label0:
        print("C' 命中：10-25% 或 中间桶上去但标签 0 → 回来拍板")
    else:
        print("边界情形：非 A' 非 B' 非 C' 的直接字面组合，按表列事实呈报")
    print(f"[v2] 完成：{args.out}（{args.run}）")


if __name__ == '__main__':
    main()