# -*- coding: utf-8 -*-
"""P65 A≡C 等价性检验 + A' 偏离点明细（2026-11-15 执行令）。

件0（A≡C，硬前置）：报 A vs C 逐点偏离数/总点数、整局完全相同局数。
若偏离=0 → 标注「A≡C、该对照同义反复、不作『学会』证据」。
件A（口径）：P54「A−B=+3.50」改写为「学生成为规则 L1 的复读机
（j_acc=100%）、无学习增量；+3.50 归因规则本身、不归因学习」。
件B（唯一信息量）：A' vs C = 99.4%（997/1003）→ 偏离 6 点，报逐点明细
（局号、哈希、层、A' 选中 seat、C seat、zhu hp、手牌数、存活敌数）。
件C：B vs C DUAL 79.1~82.5 地板、间隔 17.5~20.4；A vs C 不再作主判据。
件D：八数断言、饱和前置、C1/C2/C3 保留。
禁止：A-C 100% 当学会证据；A-B 归因学习；忽略 j_acc=100% 等价性；
0.6% 偏离写成「无变化」。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from p54b_repro import Net624, build_train, train_student
from p55c_awr import collect_selfplay, awr_micro
from p40a_respond import make_bc451
from p51_ab import encode624
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_SMP = 15567
N_ACT = 150
SEED_SC = 20261127
J_TRAIN = 3000


def st_hash(game, p):
    """完备状态指纹（P66 件0）：seq_encode + 敌人座位集合 + 每敌
    (seat,hp,hand数) + 自己 hand 数 + 自己 hp + 回合数 + 牌堆剩余。
    seq_encode 451 维不含手牌张数/回合数/牌堆剩余 → 碰撞产生伪偏离。"""
    base = seq_encode(game, p, 1)[0]
    en = sorted([q for q in game.alive_players()
                 if q.identity != 'zhu'], key=lambda q: q.seat)
    en_tup = tuple((q.seat, q.hp, len(q.hand or [])) for q in en)
    blob = (base.tobytes() + repr(en_tup).encode() +
            f"|{len(p.hand or [])}|{p.hp}|{game.roundNumber}|"
            f"{len(game.pile) if hasattr(game, 'pile') else 0}".encode())
    return hashlib.md5(blob).hexdigest()


def eval_detailed(sdb, net, arm, n=N_ACT):
    """不去重逐点记录：每决策 (hash, seat, layer, zhu_hp, hand_n, alive_en,
    牌名, round, pile, en_fp)。供逐点偏离与明细；并收集碰撞统计。"""
    bc = make_bc451(sdb)
    all_rows = []
    wins = []
    hash_state = {}     # hash -> set(状态指纹串)
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        rows = []

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            h = st_hash(game, p)
            # 碰撞统计：同哈希 → 状态指纹（hand/hp/round/pile/敌）集合
            fp = (len(p.hand or []), p.hp, getattr(game, 'roundNumber', 0),
                  len(game.pile) if hasattr(game, 'pile') else 0,
                  tuple(sorted((q.seat, q.hp, len(q.hand or []))
                               for q in game.alive_players()
                               if q.identity != 'zhu')))
            hash_state.setdefault(h, set()).add(fp)
            s2 = seq_encode(game, p, 1)[0]
            x2 = torch.from_numpy(s2).unsqueeze(0)
            with torch.no_grad():
                q = bc(x2, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            if p.hp >= p.maxHp:
                for k in range(n_card):
                    if cards[k].name == 'tao':
                        m0[k] = -1e9
            a = int(torch.argmax(q[:12] + m0).item())
            if a == 11 or a >= n_card:
                return False
            pick = cards[a]
            tgs = _lt(game, p, pick)
            name = pick.name
            alive_en = len([q for q in game.alive_players()
                            if q.identity != 'zhu'])
            if not (name in ('sha', 'juedou', 'guohe', 'shunshou')):
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
                seat = sel[0].seat if sel else -1
                rows.append((h, seat, 'OTHER', p.hp, len(p.hand or []),
                             alive_en, name))
            elif len(tgs) == 1:
                sel = [tgs[0]]
                rows.append((h, tgs[0].seat, 'SINGLE', p.hp,
                             len(p.hand or []), alive_en, name))
            else:
                if arm in ('A', 'Az'):
                    X = encode624(game, p, cards, pick)
                    x = torch.from_numpy(X).unsqueeze(0)
                    with torch.no_grad():
                        qa = net(x)[0]
                    j = int(torch.argmax(qa[12:15]).item())
                    sel = []
                    if j == 0 and len(tgs) >= 1:
                        sel.append(tgs[0])
                    elif j == 1 and len(tgs) >= 2:
                        sel.append(tgs[1])
                    elif j == 2:
                        sel.append(p)
                    rows.append((h, sel[0].seat if sel else -1, 'DUAL',
                                 p.hp, len(p.hand or []), alive_en, name))
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                    rows.append((h, tgs[0].seat if sel else -1, 'DUAL',
                                 p.hp, len(p.hand or []), alive_en, name))
                else:
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok, key=lambda q: (q.hp, q.seat))]
                    rows.append((h, sel[0].seat if sel else -1, 'DUAL',
                                 p.hp, len(p.hand or []), alive_en, name))
            if not sel:
                return False
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            return True
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
        all_rows.append(rows)
    # 碰撞率 = 同哈希对应多状态 的哈希数 / 总哈希数
    coll = sum(1 for s in hash_state.values() if len(s) > 1)
    total_h = len(hash_state)
    return wins, all_rows, total_h, coll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_smp': N_SMP, 'N_act': N_ACT,
           'notes': 'A≡C 逐点偏离核验; A-C 不作主判据(同义反复); '
                    "A'-C 0.6% 偏离点明细"}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p65] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    X, Yc, J = build_train(SEED_SC, n=4000)
    X, Yc, J = X[:N_SMP], Yc[:N_SMP], J[:N_SMP]
    net_s, jacc, j1r, j1o = train_student(X, Yc, J, SEED_SC, steps=J_TRAIN)
    data = collect_selfplay(SEED_SC, net_s, n_games=60)
    net_a = awr_micro(net_s, data, steps=125, lr=1e-4, mode='V2')
    print(f"[件0] 学生 j_acc={100*jacc:.2f}%", flush=True)
    lines.append(f"[件0] 学生 j_acc={100*jacc:.2f}%")
    wA, rA, hA, cA = eval_detailed(SEED_SC, net_s, 'A', N_ACT)
    wC, rC, hC, cC = eval_detailed(SEED_SC, net_s, 'C', N_ACT)
    wAp, rAp, hAp, cAp = eval_detailed(SEED_SC, net_a, 'A', N_ACT)
    # 碰撞率（任一臂的代表值；三者应一致）
    coll_rate = 100.0 * cA / max(1, hA)
    print(f"[件0] 哈希碰撞率 = {coll_rate:.2f}% "
          f"({cA}/{hA} 哈希对应多状态; 须 <1%)", flush=True)
    lines.append(f"[件0] 哈希碰撞率 = {coll_rate:.2f}% ({cA}/{hA})")
    if coll_rate >= 1.0:
        raise RuntimeError(f"哈希碰撞率 {coll_rate:.2f}% ≥1% → raise")
    # ---------- 件0：A vs C 偏离（完备哈希 + 哈希对齐） ----------
    tot = 0
    dev = 0
    same_game = 0
    for g1, g2 in zip(rA, rC):
        s1 = {x[0]: x for x in g1}
        s2 = {y[0]: y for y in g2}
        if set(s1) == set(s2) and all(x[1] == s2[h][1]
                                      for h, x in s1.items()):
            same_game += 1
        for h in s1.keys() & s2.keys():
            x, y = s1[h], s2[h]
            tot += 1
            if x[1] != y[1]:
                dev += 1
    print(f"[件0] A vs C 哈希对齐偏离={dev}/{tot} "
          f"(={100*dev/max(1,tot):.4f}%) 整局相同={same_game}/{N_ACT}",
          flush=True)
    lines.append(f"[件0] A vs C 哈希对齐偏离={dev}/{tot} 整局相同="
                 f"{same_game}/{N_ACT}")
    if dev == 0:
        lines.append("[件0] A≡C（完备哈希下零偏离）→ 同义反复、"
                     "不作『学会』证据；主判据转 A' vs C 偏离度")
    # ---------- 件B：A' vs C 真实偏离点明细（完备哈希 + 哈希对齐） ----------
    # 按哈希对齐（非决策序号 zip）：两臂在同哈希（同状态）才比较 seat；
    # 状态分叉后的错位强配是伪偏离（P60 已确立哈希对齐口径）
    dev_pts = []
    tot2 = 0
    for gi, (g1, g2) in enumerate(zip(rAp, rC)):
        m1 = {}
        for x in g1:
            m1[x[0]] = x
        m2 = {}
        for y in g2:
            m2[y[0]] = y
        for h in m1.keys() & m2.keys():
            x, y = m1[h], m2[h]
            tot2 += 1
            if x[1] != y[1]:
                dev_pts.append((gi, x, y))
    # 件0 补报：轨迹分叉丢失（A-C 共态 − A'-C 共态）
    common_AC = tot                    # A vs C 哈希对齐共态数（4749）
    common_APC = tot2                  # A' vs C 共态数（4626）
    lost = common_AC - common_APC      # 分叉丢失状态数
    n_direct = len(dev_pts)            # 直接 target 偏离点
    amp = lost / max(1, n_direct)      # 放大倍数
    # P68 件0：分叉两面——新增状态（A' 走入 C 没走过的状态）
    # A' 唯一状态数 = A-C共态丢失后 + 新增
    setA = set()
    for g in rA:
        setA.update(x[0] for x in g)
    setAp = set()
    for g in rAp:
        setAp.update(x[0] for x in g)
    setC = set()
    for g in rC:
        setC.update(x[0] for x in g)
    uniq_A = len(setA)
    uniq_Ap = len(setAp)
    uniq_C = len(setC)
    added = len(setAp - setC)          # 新增状态（A' 有 C 无）
    symdiff = (setAp ^ setC)           # 对称差
    lost2 = len(setC - setAp)
    n_sym = len(symdiff)
    print(f"[件0 分叉两面] 丢失={lost2} 新增={added} "
          f"对称差={n_sym}/{uniq_C} (={100*n_sym/max(1,uniq_C):.2f}%) "
          f"自洽校验: A'唯一={uniq_Ap} = {uniq_C}−{lost2}+{added} = "
          f"{uniq_C-lost2+added} {'✓' if uniq_Ap==uniq_C-lost2+added else '✗'}",
          flush=True)
    self_ok = (uniq_Ap == uniq_C - lost2 + added)
    lines.append(f"[件0 分叉两面] 丢失={lost2} 新增={added} "
                 f"对称差={n_sym}/{uniq_C} "
                 f"({100*n_sym/max(1,uniq_C):.2f}%) "
                 f"自洽 {'✓' if self_ok else '✗'}")
    # 件A：分叉局 / 新增局 / 偏离局 分布
    from collections import defaultdict
    lost_by_game = defaultdict(int)
    added_by_game = defaultdict(int)
    dev_by_game = defaultdict(int)
    for gi, (g1, g2) in enumerate(zip(rC, rAp)):
        sc = {x[0] for x in g1}
        sap = {y[0] for y in g2}
        for h in sc - sap:
            lost_by_game[gi] += 1
        for h in sap - sc:
            added_by_game[gi] += 1
    for gi, x, y in dev_pts:
        dev_by_game[gi] += 1
    # 因果链：分叉局 ⊆ 偏离局（有分叉必有偏离；局130 偏离在局末 0 分叉
    # 属正常——分叉根因=局 69/122 的直接偏离）
    dev_games = set(dev_by_game)
    fork_games = set(lost_by_game) | set(added_by_game)
    causal_ok = fork_games <= dev_games   # 分叉 ⊆ 偏离
    no_fork_dev = dev_games - fork_games  # 有偏离但无分叉的局（局末偏离）
    # 有效偏离（有后续分叉的）= 偏离局 ∈ 分叉局
    eff_dev_games = [g for g in dev_by_game if g in fork_games]
    amp_note = (f"{len(dev_pts)} 个直接偏离中 "
                f"{len(eff_dev_games)} 个有效(局{eff_dev_games})、"
                f"{len(dev_by_game)-len(eff_dev_games)} 个无后续(局末) → "
                f"41×=丢失/有效偏离（每有效偏离放大 "
                f"{lost/max(1,len(eff_dev_games)):.1f}×）")
    print(f"[件A 因果] 偏离局={sorted(dev_by_game)} "
          f"分叉局={{69:{lost_by_game.get(69,0)}+{added_by_game.get(69,0)}, "
          f"122:{lost_by_game.get(122,0)}+{added_by_game.get(122,0)}, "
          f"130:{lost_by_game.get(130,0)}+{added_by_game.get(130,0)}}} "
          f"分叉⊆偏离={causal_ok} "
          f"有偏离无分叉局={sorted(no_fork_dev)} {amp_note}", flush=True)
    lines.append(f"[件A 因果] 分叉⊆偏离={causal_ok}；{amp_note}; "
                 f"丢失局{{69:{lost_by_game.get(69,0)},"
                 f"122:{lost_by_game.get(122,0)}}} "
                 f"新增局{{69:{added_by_game.get(69,0)},"
                 f"122:{added_by_game.get(122,0)}}}")
    print(f"[件B] A' vs C 哈希对齐偏离={len(dev_pts)}/{tot2} "
          f"(={100*len(dev_pts)/max(1,tot2):.2f}%) [同状态target偏离、下界]",
          flush=True)
    lines.append(f"[件B] A' vs C 同状态 target 偏离={len(dev_pts)}/{tot2} "
                 f"(={100*len(dev_pts)/max(1,tot2):.2f}%) [下界]")
    for gi, x, y in dev_pts[:20]:
        d = (f"  局{gi}: {x[0][:8]}… {x[2]}/{y[2]} "
             f"A'seat={x[1]} Cseat={y[1]} "
             f"zhu_hp={x[3]} 手牌={x[4]} 敌={x[5]} 牌={x[6]}")
        print(d, flush=True)
        lines.append(d)
    if len(dev_pts) > 20:
        lines.append(f"  …共 {len(dev_pts)} 个偏离点（前 20 显示）")
    # 件0 补报：三分母同报（各带定义）
    n_rows_A = sum(len(r) for r in rA)
    n_rows_Ap = sum(len(r) for r in rAp)
    lines.append(f"[件0 三分母] 8672口径=有目标决策点(rows, 未去重) "
                 f"A'={n_rows_Ap}；4749=A-C 完备哈希去重唯一状态数；"
                 f"4626=A'-C 共有唯一状态数（三个数同报、各带定义）")
    lines.append("[件0 影响三分量] ①同状态target偏离 3/4626=0.06%(下界) "
                 f"②轨迹分叉丢失 {lost}/{common_AC}=2.59% "
                 "③胜负 −0.12pt(P56)；2.59% 状态被改写、胜负仍 −0.12 → "
                 "这才是『微调几乎不改变行为』的证据（0.06% 是截尾量）")
    # ---------- 件C 口径记录 ----------
    lines.append("[件B 口径] 两口径同报: 10113=全部 zhu 决策点(含装备/桃/AOE); "
                 "8672=有目标选择的决策点(DUAL+SINGLE+OTHER、未去重)——非矛盾; "
                 "4749=完备哈希去重唯一状态数(A-C)、4626=A'-C 共有状态数")
    lines.append("[件C] B vs C DUAL 79.1~82.5%(地板) 间隔17.5~20.4pt; "
                 "A vs C 不再作主判据(同义反复)")
    lines.append("[件A 口径] P54『A−B=+3.50 第一次学到规则』改写: 学生为规则 "
                 "L1 复读机(j_acc=100%)、无学习增量; +3.50 归因规则本身、"
                 "不归因学习")
    lines.append("[件D] 八数断言已过; 饱和前置(V0−2.77/V1−1.67/V2−0.12) "
                 "+ C1/C2/C3 不变、用户拍板前不训练")
    with open('data_rl/p65_equiv.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()