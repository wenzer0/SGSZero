# -*- coding: utf-8 -*-
"""E-in 输入侧可表达性判别（2026-11-15 把关方路径级重估唯一动作）。

零训练、离线、复用 a 格决策日志生成（同批 N=300, seedbase 20261127,
不产生 .epN.pt、不进 replay、不改网络权重）。

(0) 静态清点 _sha_targets/_trick_targets 传递闭包读取字段：总数 N、
    已有 X（手牌逐牌型计数已在 36 维）、部分（alive_players 集合）、
    缺失 Y——清单与计数在日志与交付。
(1) 增强集 = 缺失字段的可表达性编码：2 候选目标槽×6 + 自身5 + 局1 = 18 维
    → 增强后维度 36→54；「若接入」DQN(36→54) 参数量理论增量 = 18×128=2304
    （只报数，不接入）。
(2) 固定浅探针（容量与超参写死：MLP in→128→ReLU→24，Adam lr=1e-3，
    batch=64，epochs=40，seed=2026，85/15 划分写死、三臂同划分同 seed）：
    S0=36 维现状；S1=54 维增强；S2=36+18 打乱特征（随机行置换保维度去
    信息，控制「只是维度变多」假阳性）。同一 train 网络在 holdout 上预测
    并逐样本配对。
(3) 配对点差 + bootstrap CI(4000) + McNemar 精确 p + 标准键序
    2×2(AA,AB,BA,BB)；三臂两两 BH-FDR(0.05)，禁用批次极差作阈值。
事前判据（写死）：S1 同时显著高于 S0 与 S2 且配对 CI 下界>0 → 输入信息
缺失成立（下一训练档唯一变量=状态编码，由把关方按读数写死）；仅 train
涨 holdout 不涨 → 记忆效应，输入假设不成立，路径收口；三臂无差异 →
输入侧不是缺口来源，路径收口；中间态如实报，不预判方向。
"""
import json, math, os, random, sys, hashlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from full_dqn import state_vec, _lt

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
SEEDBASE = 20261127   # 同批（A′/基线/P2 终评 seed1 批）
N_GAMES = 300
PROBE_SEED = 2026
LR = 1e-3
BATCH = 64
EPOCHS = 40
TR_FRAC = 0.85


def enh18(g, p, card):
    """缺失字段的可表达性编码（18 维，写死）：2 候选目标槽×6 + 自身5 + 局1。"""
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
    assert len(feats) == 18, len(feats)
    return feats


def collect(seedbase, n_games):
    """同批 N 局 a 格 zhu 决策 → (x36, enh18, label24)。label 同 a24_clone。"""
    xs36, enh, labels = [], [], []
    for gi in range(n_games):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        orig_use = g.use_card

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
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return (np.stack(xs36), np.stack(enh),
            np.array(labels, dtype=np.int64))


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


def run_probe(Xtr, ytr, Xva, yva, seed):
    """固定浅探针：train 后返回 train/holdout top-1 与 holdout 预测（同网络）。"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(),
                        nn.Linear(128, 24))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    ntr = Xtr.shape[0]
    for ep in range(EPOCHS):
        perm = torch.randperm(ntr)
        for b0 in range(0, ntr, BATCH):
            idx = perm[b0:b0 + BATCH]
            xb = torch.from_numpy(Xtr[idx]).float()
            yb = torch.from_numpy(ytr[idx])
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
    with torch.no_grad():
        p_tr = net(torch.from_numpy(Xtr).float()).argmax(1).numpy()
        p_va = net(torch.from_numpy(Xva).float()).argmax(1).numpy()
    return float((p_tr == ytr).mean()), float((p_va == yva).mean()), p_va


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
    out = []
    out.append("=" * 88)
    out.append("E-in 输入侧可表达性判别（2026-11-15；零训练/离线/同批 N=300）")
    out.append(f"script={SCRIPT_HASH} seedbase={SEEDBASE} n_games={N_GAMES} "
               f"探针固定: MLP in→128→ReLU→24 lr={LR} batch={BATCH} "
               f"epochs={EPOCHS} seed={PROBE_SEED} train={TR_FRAC}")
    out.append("=" * 88)

    xs36, enh, labels = collect(SEEDBASE, N_GAMES)
    n = len(labels)
    out.append(f"[数据] a 格 zhu 决策样本 n={n}（同批 {N_GAMES} 局）；"
               f"label∈[0,24) 断言: min={labels.min()} max={labels.max()}")
    assert labels.min() >= 0 and labels.max() < 24

    # (a) 静态清点
    inventory = [
        ('q.identity（敌对/阵营）', '未进 state'),
        ('q.hp（逐目标血量）', '未进 state（仅敌 hp 和）'),
        ('q.maxHp（逐目标上限）', '未进 state'),
        ('q.countCards(h)（逐目标手牌数）', '未进 state'),
        ('q.skills（kongcheng/自愈标记）', '未进 state'),
        ('q.equips equip2（防具 藤甲/仁王盾）', '未进 state'),
        ('p.identity（跋扈分支）', '未进 state'),
        ('p.skills（paoxiao/qixi/bahu）', '未进 state'),
        ('p.hand 黑牌计数（qixi 分支）', '未进 state（32 类按牌名非颜色）'),
        ('p.weapon/距离（inRange: 攻击范围+坐骑）', '未进 state'),
        ('p.hand 逐牌型计数（32 类，sha/guohe 等）', '已在 36 维'),
        ('p.turn_flags（no_sha_limit）', '未进 state'),
        ('alive_players（敌存活人数）', '部分：集合存在但人数未编码'),
    ]
    xc = sum(1 for _, v in inventory if v.startswith('已'))
    pc = sum(1 for _, v in inventory if v.startswith('部分'))
    yc = len(inventory) - xc - pc
    out.append("\n## (a) 静态清点（_sha_targets ∪ _trick_targets 传递闭包）")
    out.append(f"  总数 N={len(inventory)}、已有 X={xc}、部分={pc}、缺失 Y={yc}"
               f"（严格口径：部分计入缺失 → Y={yc + pc}）")
    for f, s in inventory:
        out.append(f"    - {f}: {s}")

    out.append("\n## (b) 增强集与参数量理论增量（只报数，不接入）")
    out.append("  缺失 Y 字段的可表达性编码 = 2 目标槽×6 + 自身5 + 局1 = 18 维")
    out.append(f"  增强后维度 36 → {36 + 18}；DQN(36→54) 参数量理论增量 = "
               f"18×128 = {18 * 128}（enc 首层 128 隐，bias 不变；未接入）")

    rng_s = np.random.RandomState(PROBE_SEED)
    perm = rng_s.permutation(n)
    n_tr = int(n * TR_FRAC)
    tr, va = perm[:n_tr], perm[n_tr:]
    X1 = np.concatenate([xs36, enh], axis=1)
    shuf = rng_s.permutation(n)
    X2 = np.concatenate([xs36, enh[shuf]], axis=1)
    pools = {'S0_36d': xs36, 'S1_aug54': X1, 'S2_shuf54': X2}
    yt, yv = labels[tr], labels[va]
    out.append(f"  划分：train n={len(tr)}（{100 * TR_FRAC:.0f}%）、"
               f"holdout n={len(va)}——三臂同一划分，逐样本配对")

    results, corr = {}, {}
    for name, X in pools.items():
        tr1, va1, pv = run_probe(X[tr], yt, X[va], yv, PROBE_SEED)
        results[name] = {'train_top1': tr1, 'holdout_top1': va1}
        corr[name] = (pv == yv).astype(int)
        out.append(f"  [{name}] dims={X.shape[1]} train top-1={100 * tr1:.2f}% "
                   f"holdout top-1={100 * va1:.2f}%")

    out.append("\n## (d) holdout 逐样本配对（2×2 标准键序=(AA,AB,BA,BB)；BH-FDR(0.05)）")
    pairs = [('S1_aug54', 'S0_36d'), ('S1_aug54', 'S2_shuf54'),
             ('S0_36d', 'S2_shuf54')]
    pnames = ['S1>S0', 'S1>S2', 'S0>S2']
    pair_ps = []
    mapped = {}
    for (a, b), nm in zip(pairs, pnames):
        st = paired(corr[a], corr[b])
        mapped[nm] = st
        pair_ps.append(st['mcnemar'])
        out.append(f"  {nm}: point={st['point_pt']:+.2f}pt "
                   f"CI[{st['ci'][0]:+.2f},{st['ci'][1]:+.2f}] "
                   f"2×2(AA={st['aa_ab_ba_bb'][0]},AB={st['aa_ab_ba_bb'][1]},"
                   f"BA={st['aa_ab_ba_bb'][2]},BB={st['aa_ab_ba_bb'][3]}) "
                   f"McNemar={st['mcnemar']:.3e}")
    rej = bh_fdr(pair_ps)
    out.append(f"  BH-FDR(0.05): p={[round(x, 5) for x in pair_ps]} "
               f"rejected_idx={sorted(rej)}（序: {pnames}）")

    def sig(st):
        return not (st['ci'][0] <= 0 <= st['ci'][1]) or st['mcnemar'] < 0.05
    s10 = mapped['S1>S0']
    s12 = mapped['S1>S2']
    s02 = mapped['S0>S2']
    t0, h0 = results['S0_36d']['train_top1'], results['S0_36d']['holdout_top1']
    t1, h1 = results['S1_aug54']['train_top1'], results['S1_aug54']['holdout_top1']
    t2, h2 = results['S2_shuf54']['train_top1'], results['S2_shuf54']['holdout_top1']
    out.append("\n## 判定（事前判据逐字）")
    if sig(s10) and sig(s12) and s10['ci'][0] > 0 and s12['ci'][0] > 0:
        verdict = ("S1 同时显著高于 S0 与 S2 且配对 CI 下界>0 → 输入信息缺失成立；"
                   "下一训练档唯一变量 = 状态编码（其余全冻结），由把关方按读数写死")
    elif (h1 <= h0 and h1 <= h2) and (t1 > t0 + 1e-9 or t1 > t2 + 1e-9):
        verdict = ("仅 train 涨、holdout 不涨 → 记忆效应，输入假设不成立，该路径收口；"
                   "下一步技术路径由把关方按读数给出")
    elif not (sig(s10) or sig(s12) or sig(s02)):
        verdict = ("三臂无差异 → 输入侧不是该缺口来源，如实报数、路径收口")
    else:
        verdict = "中间态：如实报数，不预判方向"
    out.append(f"  S0 train/holdout={100 * t0:.2f}/{100 * h0:.2f}%  "
               f"S1={100 * t1:.2f}/{100 * h1:.2f}%  S2={100 * t2:.2f}/{100 * h2:.2f}%")
    out.append(f"  {verdict}")

    text = "\n".join(out)
    with open('data_rl/ein_probe.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    meta = {'script_hash': SCRIPT_HASH, 'seedbase': SEEDBASE, 'n': n,
            'inventory': inventory, 'results': results,
            'pairs': {k: v for k, v in mapped.items()},
            'fdr': {'p': pair_ps, 'rejected_idx': sorted(rej)},
            'verdict': verdict}
    with open('data_rl/ein_probe_result.json', 'w', encoding='utf-8') as f:
        f.write(json.dumps(meta, ensure_ascii=False, indent=1))
    print(text)


if __name__ == '__main__':
    main()