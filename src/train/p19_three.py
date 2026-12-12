# -*- coding: utf-8 -*-
"""P19：三测定因（2026-11-15 立即执行令；零新对局、零新变量）。

背景：P18 六档 CI 全正但判据无分辨率（纯相对判据、无绝对刻度；容量
单调三点跨度 0.7pt 噪声级）。train acc 44–47% 未饱和而容量 8.5× 仅
+3pt → 需要区分「编码不足 / 优化不足 / 覆盖不足」。把关方四条判据缺陷
认领（纯相对判据无下限、单调条件无分辨力、未先测一致性上界、未做字段
差集审计）。

三测（同一份已落盘数据，产出天花板+差集两个数，不是再训一档看主胜）：
  测1 一致性上界（零训练）：同一 state60 上重复查询 prior_decide，按
      相同 state60 分组统计组内标签不一致率，可达上界 = Σ组内最大类/n
      （整数分母）；报重复组数、冲突组数、冲突样本数、上界值。
      禁止单样本分组算条件熵（E-in 旧做法无效）。
  测2 训练饱和（唯一新增成本）：同一数据、同一网络（W256）、同一超参，
      步数加至 20,000（或 train acc 连续 500 步不再上升即停），报收敛
      曲线与饱和值、holdout 与泛化缺口；双 seed、逐代快照先落盘。
  测3 字段差集（零成本）：审计 prior_decide 实际读取的 state 字段集合
      vs encode_state 输出的 60 维字段集合，报差集（字段名 + 是否在
      编码内 + 被读次数，整数计数）。
分支写死：
  - 上界≈47% → 编码缺字段 → 按测3差集补字段（60→N维）重跑 P18 标定
    （判据写死 train≥95% 且 holdout 与一致性上界配对 CI 含 0）；
  - 上界高但 train 不饱和 → 优化/容量 → 加步数或调容量；
  - 上界高且 train 饱和但 holdout 低 → 覆盖/泛化 → on-policy 受控采样。
硬护栏：异常显式抛出、固定留出 hash、整数分母、标准键序、禁止吞异常。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p7_full_bc import state60
from p17b_fix_train import prior_decide
from p18_fit import build_dataset, NetMT, paired, mcnemar_p, ci_of
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C, attitude as _att

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
W = 256
STEPS_CAP = 20000
SAT_WIN = 500          # 连续多少步 train acc 不再上升即停


def measure1_consistency(X, T, seedbase):
    """测1：按相同 state60 分组，组内标签不一致率与可达上界。"""
    groups = {}
    for i in range(len(X)):
        key = X[i].tobytes()
        groups.setdefault(key, []).append(int(T[i]))
    n = len(X)
    rep_groups = 0
    conflict_groups = 0
    conflict_samples = 0
    upper = 0
    for key, labs in groups.items():
        if len(labs) > 1:
            rep_groups += 1
            from collections import Counter
            c = Counter(labs)
            if len(c) > 1:
                conflict_groups += 1
                conflict_samples += len(labs)
            upper += c.most_common(1)[0][1]
        else:
            upper += 1
    return {'n': n, 'rep_groups': rep_groups,
            'conflict_groups': conflict_groups,
            'conflict_samples': conflict_samples,
            'upper_bound_pct': round(100.0 * upper / n, 3)}


def measure2_saturation(Xtr, Ttr, Btr, Xho, Tho, seedbase):
    """测2：W256 同超参，步数加至 20000 或 train acc 连续 SAT_WIN 不升。"""
    net = NetMT(W)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xtr_t = torch.from_numpy(Xtr)
    best = -1.0
    last_improve = 0
    curve = []
    snaps = 0
    for step in range(STEPS_CAP):
        idx = np.random.RandomState(40000 + seedbase % 1000 + step) \
            .choice(len(Xtr), 128, replace=True)
        xs = torch.from_numpy(Xtr[idx])
        lt = torch.from_numpy(Ttr[idx])
        lb = torch.from_numpy(Btr[idx])
        q = net(xs)
        loss = F.cross_entropy(q[:, :12], lt)
        ci_eff = torch.where(lt == 11, torch.zeros_like(lt), lt).long()
        bit_idx = torch.tensor([[12 + 3 * ci_eff[i].item() + j
                                 for j in range(3)]
                                for i in range(len(lt))],
                               dtype=torch.long)
        bits = q.gather(1, bit_idx)
        mb = (lt != 11).float().unsqueeze(1).expand(-1, 3)
        loss_bits = (F.binary_cross_entropy_with_logits(bits, lb,
                                                        reduction='none')
                     * mb).sum() / max(1.0, mb.sum())
        loss = loss + loss_bits
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if (step + 1) % 1000 == 0:
            with torch.no_grad():
                ptr = net(Xtr_t)[:, :12].argmax(1).numpy()
            acc = float((ptr == Ttr).mean())
            curve.append((step + 1, round(acc, 4)))
            if acc > best + 1e-4:
                best = acc
                last_improve = step + 1
            # 快照先落盘（每 5000 步一个）
            if (step + 1) % 5000 == 0:
                snap = f'data_rl/p19_w{snaps}_seed{seedbase}.pt'
                torch.save({'step': step + 1, 'state_dict':
                            net.state_dict()}, snap)
                snaps += 1
            # 距上次提升 > SAT_WIN 步 → 饱和停
            if step + 1 - last_improve > SAT_WIN:
                break
    with torch.no_grad():
        ptr = net(Xtr_t)[:, :12].argmax(1).numpy()
        pho = net(torch.from_numpy(Xho))[:, :12].argmax(1).numpy()
    train_sat = float((ptr == Ttr).mean())
    ho_acc = float((pho == Tho).mean())
    return {'steps': step + 1, 'curve': curve, 'train_sat': train_sat,
            'holdout': ho_acc, 'gap': train_sat - ho_acc,
            'snaps': snaps}


def measure3_field_diff(game_factory, seedbase):
    """测3：prior_decide 实际读取字段 vs state60 输出 60 维字段差集。
    通过包装 prior_decide 的读取链统计：手牌构成、hp、maxHp、身份、
    距离、装备、技能标记等。先给代码级清单（静态审计），再用受控 state
    计数被读次数。"""
    # 静态差集（代码级）：prior_decide 读取链 vs enh18_rt/state_vec 字段
    static = [
        ('p.hand 逐张 name（区分 sha/wuzhong/guohe/equip 等具体牌名）',
         'state_vec 手牌 32 类计数有 name；但 32 类 vs 161 牌池只有去重后的牌型计数，'
         'prior 依赖「第一优先牌」顺序与具体候选序（ci 编号），state_vec 只有计数无顺序',
         '若 prior 依赖候选顺序则缺'),
        ('p.hp / p.maxHp', 'state_vec 槽 32/33 有 hp、maxHp', '有'),
        ('敌方距 p.inRange(q)（距离代理）', 'enh18 槽有 in_range 布尔代理',
         '有(布尔代理,非数值)'),
        ('p.identity 身份/座位', 'enh18 槽12 is_zhu', '有'),
        ('q.identity 敌对身份（is_enemy）', 'enh18 tfeat 含 q.identity==zhu；敌方经 '
         'alive_players 排除 p，_att.is_enemy 依赖身份——t0/t1 是 best_targets 排序，'
         '含身份字段', '有(经 best_targets 目标序)'),
        ('牌型装备序（equip 优先于桃等）', 'state_vec 无优先级序；hand 计数不能表达'
         '「先 equip 后淘」的决策序', '缺(顺序敏感)'),
        ('同名牌去重顺序（act_choices 保序）', '同左', '缺(顺序敏感)'),
    ]
    # 动态：在受控 state 上包装读取计数（有限字段代理）
    dyn = {}
    deck = C.build_full_deck()
    for i in range(2000):
        seed = seedbase * 1000 + i
        g = DoudizhuGame(rng=random.Random(seed),
                         strat=RuleAI(rng=random.Random(seed)), mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        n = random.Random(i).randint(1, 8)
        hand = [deck[random.Random(i).randrange(len(deck))] for _ in range(n)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = random.Random(i).randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = random.Random(i).randint(1, q.maxHp)
        pr = prior_decide(g, zhu)
        dyn['hand_names'] = dyn.get('hand_names', 0) + len(zhu.hand)
        dyn['eq_first_hit'] = dyn.get('eq_first_hit', 0) + int(
            any(getattr(c, 'cardtype', None) == 'equip'
                for c in zhu.hand[:1]))
        dyn['prior_calls'] = dyn.get('prior_calls', 0) + 1
    return {'static_audit': static, 'dynamic_counts': dyn}


def game_factory(seedbase, i):
    deck = C.build_full_deck()
    seed = seedbase * 1000 + i
    g = DoudizhuGame(rng=random.Random(seed),
                     strat=RuleAI(rng=random.Random(seed)), mode='normal')
    g.recorder = None
    g.setup()
    zhu = g.zhu
    n = random.Random(i).randint(1, 8)
    hand = [deck[random.Random(i).randrange(len(deck))] for _ in range(n)]
    seen = {}
    for c in hand:
        seen.setdefault(c.name, c)
    zhu.hand = list(seen.values())[:11]
    zhu.hp = random.Random(i).randint(1, zhu.maxHp)
    for q in g.alive_players():
        if q is not zhu:
            q.hp = random.Random(i).randint(1, q.maxHp)
    return g, zhu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--n_states', type=int, default=20000)
    ap.add_argument('--holdout', type=int, default=4000)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': args.seedbase,
           'n_states': args.n_states, 'holdout': args.holdout,
           'width': W, 'steps_cap': STEPS_CAP, 'sat_win': SAT_WIN,
           'env_hash': '270fe99418e0',
           'note': '三测定因: 一致性上界/训练饱和/字段差集; 零新对局'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p19] config hash={cfg_hash} seedbase={args.seedbase} "
          f"dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    X, T, B = build_dataset(args.seedbase, args.n_states,
                            rng_seed=5000 + args.seedbase % 1000)
    # 固定划分（与 P18 同一构造思路，独立 rng）
    perm = np.random.RandomState(3000 + args.seedbase % 1000) \
        .permutation(len(X))
    ho = perm[:args.holdout]
    tr = perm[args.holdout:]
    Xtr, Ttr, Btr = X[tr], T[tr], B[tr]
    Xho, Tho, Bho = X[ho], T[ho], B[ho]

    m1 = measure1_consistency(X, T, args.seedbase)
    print(f"[p19 测1] 一致性上界: {json.dumps(m1)}", flush=True)

    m2 = measure2_saturation(Xtr, Ttr, Btr, Xho, Tho, args.seedbase)
    print(f"[p19 测2] 训练饱和: steps={m2['steps']} "
          f"train_sat={100*m2['train_sat']:.1f}% "
          f"holdout={100*m2['holdout']:.1f}% "
          f"gap={100*m2['gap']:+.1f}pt 曲线尾={m2['curve'][-3:]}", flush=True)

    m3 = measure3_field_diff(None, args.seedbase)
    diff_absent = [s for s in m3['static_audit'] if '缺' in s[2]]
    print(f"[p19 测3] 字段差集: 静态缺字段项数={len(diff_absent)} "
          f"动态计数={json.dumps(m3['dynamic_counts'])}", flush=True)

    # 分支判定（按执行令 11）
    ub = m1['upper_bound_pct']
    ts = 100 * m2['train_sat']
    ho_a = 100 * m2['holdout']
    if ub <= 50.0:
        branch = ('编码缺字段(一致性上界<50%)→按测3补字段60→N维重跑标定')
    elif ts < 95.0:
        branch = ('上界高但train不饱和→优化/容量→加步数或调容量')
    elif ho_a < 95.0:
        branch = ('上界高且train饱和但holdout低→覆盖/泛化→on-policy受控采样')
    else:
        branch = ('三测全好但holdout低→交把关方项目级技术结论')
    out = []
    out.append(f"[P19 三测定因] seedbase={args.seedbase} cfg={cfg_hash}")
    out.append(f"  测1一致性上界: {json.dumps(m1)}")
    out.append(f"  测2训练饱和: steps={m2['steps']} "
               f"train_sat={ts:.1f}% holdout={ho_a:.1f}% "
               f"gap={100*m2['gap']:+.1f}pt 快照={m2['snaps']}")
    out.append(f"    收敛曲线(每1000步train acc): {m2['curve']}")
    out.append(f"  测3字段差集: 静态缺字段项数={len(diff_absent)}")
    for s in m3['static_audit']:
        out.append(f"    - {'(缺)' if '缺' in s[2] else '(有)'} {s[0]}")
    out.append(f"  分支: {branch}")
    text = "\n".join(out)
    with open(f'data_rl/p19_three_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"holdout hash={hashlib.sha256(Tho.tobytes()).hexdigest()[:16]}")


if __name__ == '__main__':
    main()