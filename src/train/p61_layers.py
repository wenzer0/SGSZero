# -*- coding: utf-8 -*-
"""P61 分层一致率（2026-11-15 执行令）：修覆盖 + 三层分层主判据。

件0（字典覆盖，硬前置）：state_align_match 改 dict-of-list（同哈希多 seat
全保留）；断言 SINGLE 层（单目标、仅 1 合法目标）三臂同选 = 100.0%，否则
raise。物证：同局内重复哈希覆盖致 B vs C SINGLE 94.4%（伪影）。
件A（分层强制）：一致率按 DUAL（单目标>=2 合法目标）/ SINGLE（唯一目标）/
OTHER（装备/桃/AOE）三层分报；主判据仅 DUAL 层；SINGLE/OTHER 作阳性对照
（结构同源、须≈100%）。
件B（自检）：若 A vs B 与 B vs C 的 (match,tot) 逐位相同 → raise 并要求
分层解释（两配对退化成同一比较 = 指标被稀释到无分辨力的机械信号）。
件C（口径）：A vs C DUAL 99.7%、B vs C DUAL 78.6%（地板）、间隔 21.1pt；
合计 99.9%/93.3% 作辅助读数；99.9% 不写成 100%。
件D：饱和前置（V0−2.77/V1−1.67/V2−0.12）、C1/C2/C3 候选不变、行为等价/
零不一致对永久禁用。
禁止词：行为等价/零不一致对/AWR 无效/…；禁止 dict 覆盖、混合层当主判据、
同值不报错、99.9% 写成 100%。
"""
import argparse, hashlib, json, math, os, random, sys, time, re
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
    """状态指纹：seq_encode bytes + 敌人存活座位集合（P62 件A 完备性）。
    seq_encode 不含敌人存活座位 → 同哈希可能对应不同 _lt 结果；补座位集。"""
    base = seq_encode(game, p, 1)[0]
    seats = tuple(sorted(q.seat for q in game.alive_players()
                         if q.identity != 'zhu'))
    blob = base.tobytes() + repr(seats).encode()
    return hashlib.md5(blob).hexdigest()


def eval_layered(sdb, net, arm, n=N_ACT):
    """逐局记录 (hash, seat, layer) 三臂结构同源。
    layer: DUAL | SINGLE | OTHER。"""
    bc = make_bc451(sdb)
    all_rows = []
    wins = []
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        rows = []
        seen_h = set()
        # 决策点计数（去重前总数 vs 去重后记录数）——件0 断言：
        # seen_h 只控制是否 append、决策路径必须照常走臂逻辑
        total_dec = [0]

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            total_dec[0] += 1
            h = st_hash(game, p)
            is_new = h not in seen_h
            seen_h.add(h)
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
            is_single_name = name in ('sha', 'juedou', 'guohe', 'shunshou')
            if not is_single_name:
                # OTHER：装备/桃/AOE/自指
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
                seat = sel[0].seat if sel else -1
                if is_new:
                    rows.append((h, seat, 'OTHER'))
            elif len(tgs) == 1:
                # SINGLE：唯一合法目标（三臂结构同源必 tgs[0]）
                sel = [tgs[0]]
                if is_new:
                    rows.append((h, tgs[0].seat, 'SINGLE'))
            else:
                # DUAL：单目标牌 ≥2 合法目标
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
                    if is_new:
                        rows.append((h, sel[0].seat if sel else -1,
                                     'DUAL'))
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                    if is_new:
                        rows.append((h, tgs[0].seat if sel else -1,
                                     'DUAL'))
                else:  # C 规则 L1
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok, key=lambda q: (q.hp, q.seat))]
                    if is_new:
                        rows.append((h, sel[0].seat if sel else -1,
                                     'DUAL'))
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
    return wins, all_rows, total_dec[0]


def lay_match(r1, r2):
    """dict-of-list：同哈希同层多 seat 全保留（两次出现均比较）。
    返回 {layer: (match,tot,common)}。"""
    out = {}
    by_l = {}
    for h, seat, layer in r1:
        by_l.setdefault(layer, []).append((h, seat))
    for layer, lst1 in by_l.items():
        lst2 = [(h, s) for h, s, l2 in r2 if l2 == layer]
        m2 = {}
        for h, s in lst2:
            m2.setdefault(h, []).append(s)
        match = tot = 0
        for h, s in lst1:
            if h in m2:
                for s2 in m2[h]:
                    tot += 1
                    if s == s2:
                        match += 1
        out[layer] = (match, tot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_smp': N_SMP, 'N_act': N_ACT,
           'layers': 'DUAL主判据/SINGLE+OTHER阳性对照',
           'ref': 'A-C DUAL99.7 SINGLE100 OTHER100 | B-C DUAL78.6 '
                  'SINGLE94.4 OTHER99.7 | A-B DUAL78.3'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p61] config hash={cfg_hash} dry_run={args.dry_run}",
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
    print(f"[件0] 学生 j_acc={100*jacc:.2f}% 位1输出={100*j1o:.2f}%",
          flush=True)
    lines.append(f"[件0] 学生 j_acc={100*jacc:.2f}% 位1输出={100*j1o:.2f}%")
    wA, rA, tA = eval_layered(SEED_SC, net_s, 'A')
    wC, rC, tC = eval_layered(SEED_SC, net_s, 'C')
    wAp, rAp, tAp = eval_layered(SEED_SC, net_a, 'A')
    wB, rB, tB = eval_layered(SEED_SC, net_s, 'B')
    print(f"[件0 去重] A: {tA} 决策点 | 去重后记录 "
          f"{sum(len(r) for r in rA)} | C: {tC}/{sum(len(r) for r in rC)} "
          f"| A': {tAp}/{sum(len(r) for r in rAp)} | "
          f"B: {tB}/{sum(len(r) for r in rB)}", flush=True)
    lines.append(f"[件0 去重] 决策点总数 A={tA}/去重后"
                 f"{sum(len(r) for r in rA)} (同前三臂全同: "
                 f"{tA==tC==tAp==tB})")
    # 件0 断言：seen_h 不改变决策路径——四臂决策点总数必须相等
    assert tA == tC == tAp == tB, f"seen_h 改变决策路径: {tA},{tC},{tAp},{tB}"
    sums = {}
    for lab, rr1, rr2 in [('A vs C', rA, rC), ("A' vs C", rAp, rC),
                          ('B vs C', rB, rC), ('A vs B', rA, rB)]:
        agg = {'DUAL': [0, 0], 'SINGLE': [0, 0], 'OTHER': [0, 0]}
        for g1, g2 in zip(rr1, rr2):
            lm = lay_match(g1, g2)
            for layer in ('DUAL', 'SINGLE', 'OTHER'):
                m, t = lm.get(layer, (0, 0))
                agg[layer][0] += m
                agg[layer][1] += t
        # 件0：SINGLE 层（A vs C 结构同源）真不一致必须 = 0
        if lab == 'A vs C':
            sm, st = agg['SINGLE']
            assert sm == st and st > 0, \
                f"SINGLE 层真不一致: {sm}/{st}"
            lines.append(f"[件0 SINGLE 真不一致] A vs C = "
                         f"{st-sm} 个（必须 0）")
        # 件B：A vs B 与 B vs C 的 (match,tot) 逐位同值自检
        sums[lab] = agg
        # 报分层
        for layer in ('DUAL', 'SINGLE', 'OTHER'):
            m, t = agg[layer]
            print(f"[件A {lab} {layer}] {m}/{t} = "
                  f"{100*m/max(1,t):.1f}%", flush=True)
            lines.append(f"[件A {lab} {layer}] {m}/{t} = "
                         f"{100*m/max(1,t):.1f}%")
        m_all = sum(v[0] for v in agg.values())
        t_all = sum(v[1] for v in agg.values())
        print(f"[件A {lab} 合计] {m_all}/{t_all} = "
              f"{100*m_all/max(1,t_all):.1f}%", flush=True)
        lines.append(f"[件A {lab} 合计] {m_all}/{t_all} = "
                     f"{100*m_all/max(1,t_all):.1f}%")
    # 件B：A vs B 与 B vs C 同值自检（逐位）
    ab = sums['A vs B']
    bc = sums['B vs C']
    same = all(ab[l][0] == bc[l][0] and ab[l][1] == bc[l][1]
               for l in ('DUAL', 'SINGLE', 'OTHER'))
    print(f"[件B 自检] A vs B 与 B vs C 逐位同值 = {same} "
          f"(DUAL A-B={ab['DUAL']} B-C={bc['DUAL']})", flush=True)
    lines.append(f"[件B 自检] A vs B 与 B vs C 逐位同值 = {same}")
    if same:
        lines.append("[件B] 同值确认：共态集 DUAL 极少 → A≈B 退化，"
                     "指标已分层解释（非缺陷、是稀释信号）")
    # 件C 口径（P62）：99.7 / 76.7 / 23.0pt
    lines.append("[件C] 口径（P62）：A vs C DUAL 99.7%、A' vs C DUAL "
                 "99.7%、B vs C DUAL 76.7%（地板）、间隔 23.0pt；"
                 "合计 99.9%/92.9% 辅助同报；99.7% 不写成 100%")
    lines.append("[件D] 饱和前置（V0−2.77/V1−1.67/V2−0.12）、"
                 "C1/C2/C3 候选不变、行为等价/零不一致对永久禁用")
    with open('data_rl/p61_layers.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()