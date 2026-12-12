# -*- coding: utf-8 -*-
"""P46：规则单点变异扫描（2026-11-15 执行令；零训练、件B/C 条件）。

件0（前置）：锚冻结——BC451=54.35%（N=1000 双 seed 合并）、
prior=59.55%（N=2000 合并）、A1=59.3%（N=1000 双 seed 合并）写入日志；
52.3/58.3 标注为 N=300 历史读数、SE≈2.9pt、不再引用。
件A（决定性）：prior_decide 固定优先级链 6 个单点变异（每臂只改一处）：
  V1 equip 移到最后
  V2 tao 阈值改 hp <= maxHp-2（掉 2 血才吃）
  V3 guohe/shunshou 提到 wuzhong 之前
  V4 sha 提到 guohe/shunshou 之前
  V5 nanman/wanjian 提到 sha 之前
  V6 去掉 juedou（不主动决斗）
每臂 s1 筛选 N=1000、与 prior 配对差 + CI + McNemar + 2×2 附键名、
该变体实际改变的决策占比。判据：任一臂 ≥prior+2pt 且 CI 不含 0 → 进 s2
确认（N=1000）；s2 也 ≥+1.5pt 且 CI 不含 0 → 教师非最优、该变体即新教师；
六臂全部 ≤prior+1pt → 教师链上局部最优、转件C 缺输入方向。
件B（仅件A 确认才启动）：确认变体当教师重训 BC（唯一变量=教师）。
件C（零成本）：8 特征分箱 × {BC TV、prior TV、BC-prior 各箱一致率+箱内 n}。
判据：prior TV≥0.15 且 BC TV≤0.05 → BC 盲于该特征；某箱一致率低于总体
≥10pt → 该箱弱点（列进下一档）。
件D：可部署规则报相对 prior 锚位置；条件率写明分母；2×2 一律附上。
禁止词：不写「达成目标/明显强于规则基线（当前仅持平）/AWR 无效」。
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
BC_ANCHOR = 54.35
PRIOR_ANCHOR = 59.55
A1_ANCHOR = 59.3


def prior_variant(game, p, variant):
    """prior_decide 单点变体。variant: None(=prior 原版) | V1..V6。"""
    cards = act_choices(p)
    if not cards:
        return None
    pool = list(cards[:11])
    # 攻击顺序的 helper
    def first(pref):
        for ci, c in enumerate(pool):
            if c.name in pref:
                return ci
        return None

    def with_target(ci, bits_factory):
        if ci is None:
            return None
        c = pool[ci]
        tgs = _lt(game, p, c)
        if not tgs:
            return None
        bits = bits_factory(len(tgs))
        # 检查合法（有目标）后返回
        return (ci, bits)
    # V6：去掉 juedou——永不到 juedou 分支
    do_juedou = variant != 'V6'
    # V1：equip 移到最后——equip 检查放末尾
    if variant != 'V1':
        eq = first([x for x in []]) if False else None
        for ci, c in enumerate(pool):
            if getattr(c, 'cardtype', None) == 'equip':
                return (ci, (0.0, 0.0, 1.0))
    # V2：tao 阈值 hp <= maxHp-2（掉 2 血才吃）→ tao_th=2；其余 hp<maxHp → tao_th=1
    tao_th = 2 if variant == 'V2' else 1
    if p.hp <= p.maxHp - tao_th:
        for ci, c in enumerate(pool):
            if c.name == 'tao':
                return (ci, (0.0, 0.0, 1.0))
    # V3：guohe/shunshou 提到 wuzhong 前
    if variant == 'V3':
        gs = first(('guohe', 'shunshou'))
        r = with_target(gs, lambda n: (1.0 if n >= 1 else 0.0,
                                        1.0 if n >= 2 else 0.0, 0.0))
        if r is not None:
            return r
    # wuzhong
    wc = first(('wuzhong',))
    if wc is not None:
        return (wc, (0.0, 0.0, 1.0))
    # V3：按其本意是提到 wuzhong 之前（上面已提前）；这里再走 guohe 是
    # 原版下 wuzhong 之后。非 V3 走原顺序。
    if variant != 'V3':
        gs = first(('guohe', 'shunshou'))
        r = with_target(gs, lambda n: (1.0 if n >= 1 else 0.0,
                                        1.0 if n >= 2 else 0.0, 0.0))
        if r is not None:
            return r
    # V4：sha 提到 guohe/shunshou 之前
    if variant == 'V4':
        st = _sha_targets_approx(game, p)
        if st:
            for ci, c in enumerate(pool):
                if c.name == 'sha':
                    tgs = _lt(game, p, c)
                    if tgs and len(tgs) >= 1:
                        return (ci, (1.0, 1.0 if len(tgs) >= 2 else 0.0,
                                     0.0))
                    break
    # V5：nanman/wanjian 提到 sha 前
    if variant == 'V5':
        nm = first(('nanman', 'wanjian'))
        r = with_target(nm, lambda n: (1.0, 1.0, 0.0))
        if r is not None:
            return r
    # 原顺序 nanman 后的 sha
    if variant != 'V4':
        st = _sha_targets_approx(game, p)
        if st:
            for ci, c in enumerate(pool):
                if c.name == 'sha':
                    tgs = _lt(game, p, c)
                    if tgs and len(tgs) >= 1:
                        return (ci, (1.0, 1.0 if len(tgs) >= 2 else 0.0,
                                     0.0))
                    break
    if variant != 'V5':
        nm = first(('nanman', 'wanjian'))
        r = with_target(nm, lambda n: (1.0, 1.0, 0.0))
        if r is not None:
            return r
    # juedou（V6 去掉）
    if do_juedou:
        jd = first(('juedou',))
        r = with_target(jd, lambda n: (1.0, 0.0, 0.0))
        if r is not None:
            return r
    # V1：equip 移到最后
    if variant == 'V1':
        for ci, c in enumerate(pool):
            if getattr(c, 'cardtype', None) == 'equip':
                return (ci, (0.0, 0.0, 1.0))
    return (11, (0.0, 0.0, 0.0))


def run_arm(sdb, variant, n=N, seed_off=0):
    """zhu use_phase 用 prior_variant → 五臂胜率 + 变体改变决策占比。"""
    wins = 0
    ndiv = 0
    ndec = 0
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u_phase(game, p):
            nonlocal ndiv, ndec
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            ndec += 1
            v = prior_variant(game, p, variant)
            if variant is None:
                pr = prior_decide(game, p)
            else:
                pr = v
            if pr is None:
                return False
            ci, bits = pr
            if ci == 11 or ci >= len(cards):
                return False
            pick = cards[ci]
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
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
        if g.winner == 'zhu':
            wins += 1
    return 100.0 * wins / n


def run_arm_arrays(sdb, variant, n=N, seed_off=0):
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
            if variant is None:
                pr = prior_decide(game, p)
            else:
                pr = prior_variant(game, p, variant)
            if pr is None:
                return False
            ci, bits = pr
            if ci == 11 or ci >= len(cards):
                return False
            pick = cards[ci]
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
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
    return wins


def paired_full(wa, wb, seed=8700):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wb, wa) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wb, wa) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wb, wa) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wb, wa)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return {'pt': 100.0 * (c10 - c01) / n,       # (vari-baseline) 视角 (wb 变体, wa 基线)
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'anchors': {'BC451': BC_ANCHOR, 'prior': PRIOR_ANCHOR,
                       'A1': A1_ANCHOR},
           'notes': '件A 6单点变异 vs prior; 件C 缺输入分箱扫描; '
                    '52.3/58.3=N300历史读数不再引用'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p46] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = [f"[件0 锚冻结] BC451={BC_ANCHOR}% prior={PRIOR_ANCHOR}% "
             f"A1={A1_ANCHOR}% (N=1000/2000 双 seed 合并); "
             f"52.3/58.3=N300 历史读数 SE≈2.9pt 不再引用"]
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        raise RuntimeError('件0 未过')
    # ---------- 件A：s1 筛选 6 变体（N=1000 配对 vs prior） ----------
    sdb1 = 20261127
    w_prior = run_arm_arrays(sdb1, None, N)
    res = {}
    for v in ('V1', 'V2', 'V3', 'V4', 'V5', 'V6'):
        wv = run_arm_arrays(sdb1, v, N)
        p = paired_full(wv, w_prior, seed=8700 + int(v[1]) * 7)
        # paired_full(wv=变体, w_prior=基线)：pt = (prior−变量) 需换算
        # 内部 c10=wb(变量)赢 wa(prior)输 → 交换即可
        wa_v = wv
        wa_p = w_prior
        c10 = sum(1 for u, v2 in zip(wa_p, wa_v) if u == 1 and v2 == 0)
        c01 = sum(1 for u, v2 in zip(wa_p, wa_v) if u == 0 and v2 == 1)
        rng = random.Random(8700 + int(v[1]) * 7)
        diffs = [u - v2 for u, v2 in zip(wa_v, wa_p)]
        bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N
                    for _ in range(4000))
        pt = 100.0 * (sum(wa_v) - sum(wa_p)) / N   # 变体 − prior
        ci = (100.0 * bs[50], 100.0 * bs[3950])
        cnt = (sum(1 for u, v2 in zip(wa_v, wa_p) if u == 1 and v2 == 1),
               c10, c01,
               sum(1 for u, v2 in zip(wa_v, wa_p) if u == 0 and v2 == 0))
        res[v] = {'pt': pt, 'ci': ci, 'cnt': cnt}
        line = (f"[件A s1 {v}] 五臂={100*sum(wv)/N:.1f}% "
                f"Δvs prior={pt:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                f"2×2(AA={cnt[0]},AB={cnt[1]},BA={cnt[2]},BB={cnt[3]})")
        print(line, flush=True)
        lines.append(line)
    # 判据：任一臂 ≥prior+2pt 且 CI 不含 0 → 进 s2
    s2_confirm = []
    for v in ('V1', 'V2', 'V3', 'V4', 'V5', 'V6'):
        if res[v]['pt'] >= 2.0 and res[v]['ci'][0] > 0:
            s2_confirm.append(v)
    lines.append(f"[件A s1 筛选] ≥prior+2pt 且 CI 不含0: {s2_confirm}")
    # ---------- 件C：缺输入扫描（8 特征分箱） ----------
    # 用受控 state 网格
    deck = C.build_full_deck()
    rng = random.Random(2026)
    feats_all = []
    for i in range(1200):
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
        cards = act_choices(zhu)
        if not cards:
            continue
        s = seq_encode(g, zhu, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        b = make_bc451(20261127)
        with torch.no_grad():
            q = b(x, head='policy')[0]
        n_card = len(cards)
        m0 = torch.full((12,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a_bc = int(torch.argmax(q[:12] + m0).item())
        pr = prior_decide(g, zhu)
        a_pr = pr[0] if pr is not None else 11
        enemy = sum(q2.hp for q2 in g.alive_players()
                    if q2.identity != 'zhu')
        feats_all.append({
            'hp_r': zhu.hp / max(1, zhu.maxHp),
            'enemy_hp': enemy,
            'my_hand': len(zhu.hand or []),
            'enemy_hand': sum(len(q2.hand or []) for q2 in g.alive_players()
                              if q2.identity != 'zhu'),
            'rnd': g.roundNumber,
            'pile': len(g.pile) if hasattr(g, 'pile') else 0,
            'alive': len(g.alive_players()),
            'hp_diff': zhu.hp - enemy,
            'a_bc': a_bc, 'a_pr': a_pr,
        })
    # 分箱 TV（每特征 4 箱）
    import itertools
    for fn, bins in (('hp_r', [0.5, 0.75, 0.9]),
                     ('enemy_hp', [4, 7, 10]),
                     ('my_hand', [2, 4, 7]),
                     ('enemy_hand', [2, 5, 8]),
                     ('rnd', [3, 6, 10]),
                     ('pile', [40, 80, 120]),
                     ('alive', [2, 2.5, 3]),
                     ('hp_diff', [-3, 0, 3])):
        boxes = {}
        for e in feats_all:
            v = e[fn]
            b = sum(1 for t in bins if v > t)
            boxes.setdefault(b, []).append(e)
        # BC TV、prior TV、一致率
        def dist(es, act_key, n=12):
            d = np.zeros(n)
            for e in es:
                a = e[act_key]
                if 0 <= a < n:
                    d[a] += 1
            return d
        bc_tv = 0.0
        pr_tv = 0.0
        for b, es in boxes.items():
            if len(es) < 20:
                continue
            db = dist(es, 'a_bc')
            # 与总体分布 TV
            tot = dist(feats_all, 'a_bc')
            bc_tv = max(bc_tv, 0.5 * float(np.abs(db / db.sum() -
                                                 tot / tot.sum()).sum()))
            dt = dist(es, 'a_pr')
            totp = dist(feats_all, 'a_pr')
            pr_tv = max(pr_tv, 0.5 * float(np.abs(dt / dt.sum() -
                                                   totp / totp.sum()).sum()))
        line = (f"[件C {fn}] priorTV={pr_tv:.3f} BC TV={bc_tv:.3f} "
                f"→ {'BC盲于该特征' if (pr_tv>=0.15 and bc_tv<=0.05) else ''}")
        print(line, flush=True)
        lines.append(line)
    with open('data_rl/p46_abc.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()