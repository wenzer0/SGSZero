# -*- coding: utf-8 -*-
"""E-in 换量具重测（2026-11-15 把关方唯一路径）：增强状态编码 × a 格决策蒸馏。

量具 = BC 监督通路（a24_clone 同款 DQN 蒸馏：enc 128-128 + head_play 24，
lr=1e-3, batch=64, epochs=120, 85/15 划分）。老师 = 引擎内 a 格规则 AI
在完整规则集 hash 270fe99418e0 下、agent 已接管 2 接口（use_phase_action /
choose_discard）上的决策日志；同批 300 局（seedbase 20261127）；不引入外部
数据、不换策略来源、不换题目；零 RL、不进 replay、不接 RL 初始化。

三臂（同批逐样本配对）：S0=36 维现状、S1=36+18 增强、S2=36+18 行序置换打乱
（S2「打乱」= 同一样本集内对 enh 行整体 permutation，脚注口径写死）。
量具效度阳性对照（判据 12，写死）：36 维臂 holdout top-1 须复现历史 a 格
克隆 30-32%；不达标 → 整批作废、不重跑、不补采样、不调超参。
主判据（判据 13，写死）：54 维臂相对 36 维臂 holdout top-1 逐样本配对
CI 下界 > 0 → 增强编码成立；未达 → 不再在编码/探针/BC 派生，转完整规则
自对弈路径由把关方按读数给配置；报绝对 holdout 与 c 格 98% 差距作诊断量，
不预设绝对达标线；策略主胜仅次要诊断量不作达标判据。
配对一律 bootstrap CI(4000) + McNemar 精确 + BH-FDR（全族 3 检验 +
脚注判据相关 m=2 族并报）；2×2 写死标准键序 (AA,AB,BA,BB)。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from full_dqn import DQN, state_vec, _lt

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
SEEDBASE = 20261127
N_GAMES = 300
EPOCHS = 120
LR = 1e-3
BATCH = 64
TR_FRAC = 0.85
N_IN = 54  # 增强维度 = 36 + 18


# ---- (d) 13 字段 → 18 维逐项映射表（实现层前置） ----
ENH_MAP = [
    ('槽0 (t0.identity)', 'q.identity → 候选目标槽0身份(zhu=1/fan=0)', '已覆盖'),
    ('槽1 (t0.hp)', 'q.hp → 候选目标槽0血量', '已覆盖'),
    ('槽2 (t0.maxHp)', 'q.maxHp → 候选目标槽0上限', '已覆盖'),
    ('槽3 (t0.hand_n)', 'q.countCards(h) → 候选目标槽0手牌数', '已覆盖'),
    ('槽4 (t0.equip2_mask)', 'q.equips(equip2 防具存在) 压维=存在布尔', '已覆盖(布尔压维)'),
    ('槽5 (t0.in_range)', 'p.weapon+距离 压维=p.inRange(q) 布尔代理', '部分(布尔代理)'),
    ('槽6 (t1.identity)', 'q.identity → 候选目标槽1', '已覆盖'),
    ('槽7 (t1.hp)', 'q.hp → 候选目标槽1', '已覆盖'),
    ('槽8 (t1.maxHp)', 'q.maxHp → 候选目标槽1', '已覆盖'),
    ('槽9 (t1.hand_n)', 'q.countCards(h) → 候选目标槽1', '已覆盖'),
    ('槽10 (t1.equip2_mask)', 'q.equips(equip2) 压维=存在布尔', '已覆盖(布尔压维)'),
    ('槽11 (t1.in_range)', 'p.weapon+距离 压维=p.inRange(q) 布尔代理', '部分(布尔代理)'),
    ('槽12 (is_zhu)', 'p.identity(zhu=1)（跋扈分支）', '已覆盖'),
    ('槽13-15 (skills3)', 'p.skills paoxiao/qixi/bahu 三 bit', '已覆盖(仅3技能)'),
    ('槽16 (black_n)', 'p.hand 黑牌计数（qixi 分支）', '已覆盖'),
    ('槽17 (enemy_alive_n)', 'alive_players 敌方存活人数', '已覆盖'),
    ('未覆盖-a (q.skills)', 'q.skills kongcheng/jijiu/qingnang 关键技能标记', '未覆盖（压维方案：目标槽 skill bit，本轮18维未含）'),
    ('未覆盖-b (p.turn_flags)', 'p.turn_flags no_sha_limit 临时标记', '未覆盖'),
    ('未覆盖-c (weapon/distance 数值)', '攻击范围数值/坐骑/武器名（仅 in_range 布尔代理）', '未覆盖（数值维）'),
]
NOT_COVERED = ['q.skills(kongcheng/自愈)', 'p.turn_flags(no_sha_limit)',
               'p.weapon/距离数值(仅 in_range 布尔代理)']


def enh18(g, p, card):
    tgs = _lt(g, p, card)
    def tfeat(q):
        if q is None:
            return [0.0] * 6
        return [1.0 if q.identity == 'zhu' else 0.0, float(q.hp), float(q.maxHp),
                float(q.countCards('h')),
                1.0 if q.getEquip('equip2') else 0.0,
                1.0 if p.inRange(q) else 0.0]
    t0 = tgs[0] if len(tgs) > 0 else None
    t1 = tgs[1] if len(tgs) > 1 else None
    feats = tfeat(t0) + tfeat(t1)
    feats += [1.0 if p.identity == 'zhu' else 0.0,
              1.0 if 'paoxiao' in p.skills else 0.0,
              1.0 if 'qixi' in p.skills else 0.0,
              1.0 if 'bahu' in p.skills else 0.0,
              float(sum(1 for c in getattr(p, 'hand', []) or []
                        if getattr(c, 'color', None) == 'black')),
              float(sum(1 for q in g.alive_players()
                        if q is not p and _att.is_enemy(g, p, q)))]
    assert len(feats) == 18
    return feats


def collect(seedbase, n_games):
    """同批 N 局 a 格 zhu 决策：
    use_phase 出牌：24 槽 label（a24_clone 同口径，无 PASS 槽样本）；
    choose_discard：2 槽（弃前 num / 弃后 num），不可映射计为其它。"""
    xs36, enh, labels = [], [], []
    d_xs, d_lab, d_other = [], [], 0
    for gi in range(n_games):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        orig_use = g.use_card
        orig_disc = base.choose_discard

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, c in enumerate(hand[:11]):
                    if c is card:
                        idx = ci
                        break
                if idx is not None:
                    tgs = _lt(g, p, card)
                    tgt_idx = 0
                    if targets and tgs and len(tgs) >= 2 \
                            and tgs.index(targets[0]) == 1:
                        tgt_idx = 1
                    xs36.append(state_vec(g, p).copy())
                    enh.append(enh18(g, p, card))
                    labels.append(idx * 2 + tgt_idx)
            return orig_use(p, card, targets or [],
                            as_card=as_card, virtual_from=virtual_from)

        def p_disc(self, game, p, num, area='h', prompt=''):
            nonlocal d_other
            r = orig_disc(game, p, num, area, prompt)
            if p is g.zhu and r:
                hand = list(getattr(p, 'hand', []) or [])
                if num > 0 and len(hand) >= num:
                    fwd = hand[:num]
                    bwd = hand[-num:]
                    sn = sorted((getattr(c, 'cid', id(c)) for c in r))
                    if sorted(getattr(c, 'cid', id(c)) for c in fwd) == sn:
                        d_lab.append(0)
                    elif sorted(getattr(c, 'cid', id(c)) for c in bwd) == sn:
                        d_lab.append(1)
                    else:
                        d_other += 1
            return r
        g.use_card = probe
        base.choose_discard = p_disc.__get__(base, type(base))
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return (np.stack(xs36), np.stack(enh),
            np.array(labels, dtype=np.int64),
            np.array(d_lab, dtype=np.int64) if d_lab else np.zeros(0, np.int64),
            d_other)


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def bh_fdr(ps, alpha=0.05):
    m = len(ps)
    order = sorted(range(m), key=lambda i: (ps[i], i))
    srt = [ps[i] for i in order]
    cut = -1
    for k in range(1, m + 1):
        if srt[k - 1] <= (k / m) * alpha:
            cut = k
    return set(order[:cut]) if cut >= 0 else set()


def distill(Xtr, ytr, Xva, yva, net_seed):
    torch.manual_seed(net_seed); np.random.seed(net_seed); random.seed(net_seed)
    net = DQN(Xtr.shape[1], 24)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ntr = Xtr.shape[0]
    for ep in range(EPOCHS):
        perm = torch.randperm(ntr)
        for b0 in range(0, ntr, BATCH):
            idx = perm[b0:b0 + BATCH]
            opt.zero_grad()
            loss = F.cross_entropy(net(torch.from_numpy(Xtr[idx]).float()),
                                   torch.from_numpy(ytr[idx]))
            loss.backward()
            opt.step()
    with torch.no_grad():
        p_tr = net(torch.from_numpy(Xtr).float()).argmax(1).numpy()
        p_va = net(torch.from_numpy(Xva).float()).argmax(1).numpy()
    n_params = sum(p.numel() for p in net.parameters())
    return (float((p_tr == ytr).mean()), float((p_va == yva).mean()),
            p_va, n_params)


def paired(corr_a, corr_b):
    n = len(corr_a)
    aa = int((corr_a & corr_b).sum())
    ab = int((corr_a & (1 - corr_b)).sum())
    ba = int(((1 - corr_a) & corr_b).sum())
    bb = n - aa - ab - ba
    diffs = [int(a) - int(b) for a, b in zip(corr_a, corr_b)]
    rng = random.Random(777)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return {'point_pt': 100.0 * (ab - ba) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'aa_ab_ba_bb': (aa, ab, ba, bb),
            'mcnemar': mcnemar_p(ab, ba)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net_seed', type=int, default=2026)
    ap.add_argument('--partition_seed', type=int, default=2026)
    ap.add_argument('--out_prefix', default='ein_d')
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'teacher': 'a格ruleAI',
              'env_hash': '270fe99418e0', 'interfaces': ['use_phase_action',
                                                         'choose_discard'],
              'seedbase': SEEDBASE, 'n_games': N_GAMES, 'epochs': EPOCHS,
              'lr': LR, 'batch': BATCH, 'tr_frac': TR_FRAC,
              'net_seed': args.net_seed, 'partition_seed': args.partition_seed,
              'net': 'DQN(36|54,24) enc128-128', 'audio': None,
              'adv': 'S2=行序置换(enh整体permutation)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[ein-distill] config hash={cfg_hash} net_seed={args.net_seed} "
          f"partition={args.partition_seed}", flush=True)

    out = []
    out.append("E-in 换量具重测（增强编码 × a 格决策蒸馏） net_seed=%d cfg=%s"
               % (args.net_seed, cfg_hash))

    # (d) 映射表
    out.append("## (d) 13 字段 → 18 维逐项映射（实现层前置）")
    covered = sum(1 for _, _, s in ENH_MAP[:17] if s.startswith('已'))
    partial = sum(1 for _, _, s in ENH_MAP[:17] if s.startswith('部分'))
    out.append(f"  18 维覆盖未编码字段 12 项中的 {covered} 项覆盖 + "
               f"{partial} 项布尔代理，未覆盖 {len(NOT_COVERED)} 项："
               + '；'.join(NOT_COVERED))
    for dim, src, st in ENH_MAP:
        out.append(f"    - {dim}: {src} [{st}]")

    xs36, enh, labels, d_lab, d_other = collect(SEEDBASE, N_GAMES)
    n = len(labels)
    out.append(f"## 数据（同批 {N_GAMES} 局）")
    out.append(f"  use_phase 出牌标签 n={n}，label∈[0,24) min={labels.min()} "
               f"max={labels.max()}；discard 可映射 n={len(d_lab)}（0/1 分布："
               f"前num={int((d_lab == 0).sum())} 后num={int((d_lab == 1).sum())}）"
               f"，不可映射其它 {d_other}")
    assert labels.min() >= 0 and labels.max() < 24

    rng_s = np.random.RandomState(args.partition_seed)
    perm = rng_s.permutation(n)
    n_tr = int(n * TR_FRAC)
    tr, va = perm[:n_tr], perm[n_tr:]
    X1 = np.concatenate([xs36, enh], axis=1)
    shuf = rng_s.permutation(n)
    X2 = np.concatenate([xs36, enh[shuf]], axis=1)
    yt, yv = labels[tr], labels[va]
    out.append(f"  划分 train={len(tr)} holdout={len(va)}（同划分逐样本配对）")

    pools = {'S0_36d': xs36, 'S1_aug54': X1, 'S2_shuf54': X2}
    results, corr = {}, {}
    for name, X in pools.items():
        tr1, va1, pv, np_ = distill(X[tr], yt, X[va], yv, args.net_seed)
        results[name] = {'train_top1': tr1, 'holdout_top1': va1,
                         'n_params': np_}
        corr[name] = (pv == yv).astype(int)
        out.append(f"  [{name}] dims={X.shape[1]} params={np_} "
                   f"train={100 * tr1:.2f}% holdout={100 * va1:.2f}%")

    out.append("## 配对（holdout 逐样本；bootstrap CI 4000 + McNemar + 标准键序）")
    pairs = [('S1_aug54', 'S0_36d'), ('S1_aug54', 'S2_shuf54'),
             ('S0_36d', 'S2_shuf54')]
    pnames = ['S1>S0', 'S1>S2', 'S0>S2']
    pair_ps, mapped = [], {}
    for (a, b), nm in zip(pairs, pnames):
        st = paired(corr[a], corr[b])
        mapped[nm] = st
        pair_ps.append(st['mcnemar'])
        out.append(f"  {nm}: point={st['point_pt']:+.2f}pt "
                   f"CI[{st['ci'][0]:+.2f},{st['ci'][1]:+.2f}] "
                   f"2×2(AA={st['aa_ab_ba_bb'][0]},AB={st['aa_ab_ba_bb'][1]},"
                   f"BA={st['aa_ab_ba_bb'][2]},BB={st['aa_ab_ba_bb'][3]}) "
                   f"McNemar={st['mcnemar']:.3e}")
    rej3 = bh_fdr(pair_ps)
    rej2 = bh_fdr(pair_ps[:2])
    out.append(f"  BH-FDR 全族(m=3): p={[round(x, 5) for x in pair_ps]} "
               f"rejected={sorted(rej3)}；判据相关 m=2 族（S1>S0,S1>S2）阈值"
               f"0.025：rejected={sorted(rej2)}（脚注口径）")

    # 量具效度阳性对照（判据 12）
    h0 = results['S0_36d']['holdout_top1'] * 100.0
    ok0 = 30.0 <= h0 <= 32.0
    out.append("## 量具效度阳性对照（判据 12，写死）")
    out.append(f"  S0(36 维) holdout={h0:.2f}% vs 历史 a 格克隆 30-32% → "
               f"{'PASS' if ok0 else '不达标'}"
               + ('' if ok0 else ' → 整批作废、不重跑、不补采样、不调超参'))

    s10 = mapped['S1>S0']
    main_ok = s10['ci'][0] > 0
    out.append("## 主判据（判据 13：S1>S0 holdout 配对 CI 下界>0）")
    out.append(f"  S1>S0 point={s10['point_pt']:+.2f}pt "
               f"CI[{s10['ci'][0]:+.2f},{s10['ci'][1]:+.2f}] → "
               f"{'增强编码成立' if (ok0 and main_ok) else '未达'}"
               + ('（量具效度过）' if ok0 else '（量具效度未过，主判据不判）'))
    out.append(f"  绝对 holdout 与 c 格 98% 差距（诊断量，不预设达标线）："
               f"S1={100 * results['S1_aug54']['holdout_top1']:.2f}% "
               f"差距={98 - 100 * results['S1_aug54']['holdout_top1']:.2f}pt；"
               f"S0={h0:.2f}% 差距={98 - h0:.2f}pt")

    verdict = ('量具效度复现 + S1>S0 配对 CI 下界>0 → 增强编码成立；'
               '下一档配置（唯一变量=状态编码）由把关方按读数写死'
               if (ok0 and main_ok) else
               ('量具效度未复现 → 整批作废（判据 12）；报数待把关方按读数定'
                if not ok0 else
                'S1>S0 配对 CI 下界未转正 → 未达主判据；不再在编码/探针/BC '
                '派生任何新动作，转完整规则自对弈路径由把关方按读数给具体配置'))
    out.append(f"## 判定：{verdict}")

    text = "\n".join(out)
    fn = f'data_rl/{args.out_prefix}_ns{args.net_seed}.log'
    with open(fn, 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    meta = {'config_hash': cfg_hash, 'net_seed': args.net_seed,
            'n': n, 'results': results, 'pairs': mapped,
            'fdr3': {'p': pair_ps, 'rejected': sorted(rej3)},
            'fdr2': {'p': pair_ps[:2], 'rejected': sorted(rej2),
                     'alpha_per_test': 0.025},
            'positive_control': {'s0_holdout': h0, 'pass': ok0},
            'main_criterion': {'ok': ok0 and main_ok, 'ci': s10['ci']},
            'discard': {'mapped': len(d_lab), 'd0': int((d_lab == 0).sum()),
                        'd1': int((d_lab == 1).sum()), 'other': d_other},
            'verdict': verdict}
    with open(fn.replace('.log', '_result.json'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=1))
    print(text)


if __name__ == '__main__':
    main()