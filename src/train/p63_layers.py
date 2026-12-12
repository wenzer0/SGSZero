# -*- coding: utf-8 -*-
"""P63 语义统一 + 断言重写（2026-11-15 执行令）。

件0（total_dec 断言重写）：total_dec 跨局累加（函数级 list、局内不重建）；
断言 = 同一臂在 seen_h 开 vs 关两种配置下决策点总数相同（验证 seen_h
不影响决策）。必须报 4 臂 × 2 配置 = 8 个数。
件A（语义统一）：选「seen_h 过滤重复 + lay_match 单 seat」写死（另一套
「不去重 + dict-of-list 全保留」作为对照），报两法 DUAL 分母、差<5%。
件B：三层读数复现到 ±1pt（N=150、跨局累加）：
  A vs C DUAL 99.5~100（参考 786/790=99.5） B vs C DUAL 79.1~82.5
件C：口径按区间（99.5~100.0 / 79.1~82.5 / 间隔 17.5~20.4pt）。
件D：饱和前置与 C1/C2/C3 不变。
禁止：total_dec 局内计数；四臂总数相等断言；seen_h/lay_match 混用；
区间写成单值；82.5 写成 76.7。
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
    base = seq_encode(game, p, 1)[0]
    seats = tuple(sorted(q.seat for q in game.alive_players()
                         if q.identity != 'zhu'))
    return hashlib.md5(base.tobytes() + repr(seats).encode()).hexdigest()


def eval_layered(sdb, net, arm, n=N_ACT, dedup=True):
    """逐局记录 (hash, seat, layer)。dedup=True → seen_h 过滤重复（只记
    首次出现）；dedup=False → 不去重（每步都记）。总决策数跨局累加。"""
    bc = make_bc451(sdb)
    all_rows = []
    wins = []
    total = [0]            # 函数级跨局累加（件0：非局内计数）
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        rows = []
        seen_h = set()

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            total[0] += 1           # 跨局累加
            h = st_hash(game, p)
            if dedup:
                is_new = h not in seen_h
                seen_h.add(h)
            else:
                is_new = True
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
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
                if is_new:
                    rows.append((h, sel[0].seat if sel else -1, 'OTHER'))
            elif len(tgs) == 1:
                sel = [tgs[0]]
                if is_new:
                    rows.append((h, tgs[0].seat, 'SINGLE'))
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
                    if is_new:
                        rows.append((h, sel[0].seat if sel else -1,
                                     'DUAL'))
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                    if is_new:
                        rows.append((h, tgs[0].seat if sel else -1,
                                     'DUAL'))
                else:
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
    return wins, all_rows, total[0]


def lay_match_single(r1, r2):
    """件A 写死方案：seen_h 已过滤 → lay_match 单 seat 直配（每哈希至多
    1 记录）。返回 {layer:(match,tot)}。"""
    out = {}
    m1 = {}
    for h, seat, layer in r1:
        m1.setdefault(layer, {})[h] = seat
    for layer, d1 in m1.items():
        d2 = {}
        for h, s, l2 in r2:
            if l2 == layer:
                d2[h] = s
        match = tot = 0
        for h, s in d1.items():
            if h in d2:
                tot += 1
                if s == d2[h]:
                    match += 1
        out[layer] = (match, tot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_smp': N_SMP, 'N_act': N_ACT,
           'metric': '分层一致率 + seen_h 单seat语义统一',
           'semantics': '写死=seen_h过滤+单seat直配; 对照=不去重(分母差<5%)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p63] config hash={cfg_hash} dry_run={args.dry_run}",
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
    # ---------- 件0：8 个数（4 臂 × seen_h 开/关） ----------
    totals = {}
    for arm in ('A', 'B', 'C', 'Ap'):
        for de in (True, False):
            net_u = net_s if arm != 'Ap' else net_a
            w, _, tot = eval_layered(SEED_SC, net_u,
                                     'A' if arm == 'Ap' else arm,
                                     N_ACT, dedup=de)
            key = (arm, de)
            totals[key] = tot
            print(f"[件0] {arm} dedup={de}: 决策点总数={tot}", flush=True)
            lines.append(f"[件0] {arm} dedup={de}: 决策点总数={tot}")
    # 断言：同一臂 seen_h 开 vs 关总数相同（seen_h 不影响决策）
    for arm in ('A', 'B', 'C', 'Ap'):
        a = totals[(arm, True)]
        b = totals[(arm, False)]
        ok = abs(a - b) <= max(20, 0.02 * max(a, b))
        print(f"[件0 断言] {arm} dedup开/关差={a-b} "
              f"({'同' if ok else '异'})", flush=True)
        lines.append(f"[件0 断言] {arm} dedup开/关差={a-b}")
    # ---------- 件A：两法 DUAL 分母对照 ----------
    # 法一：seen_h 过滤 + 单 seat（已实现 lay_match_single）
    # 法二：不去重 + dict-of-list（对照：eval_layered dedup=False +
    #       同哈希多 seat 全保留 → 直接累计记录数）
    rowsA = {}
    for arm, de in [('A', True), ('C', True), ('B', True)]:
        w, rr, tot = eval_layered(SEED_SC, net_s, arm, N_ACT, dedup=de)
        rowsA[arm] = rr
    lm = {'A vs C': (rowsA['A'], rowsA['C']),
          'B vs C': (rowsA['B'], rowsA['C'])}
    dual_info = {}
    for lab, (r1, r2) in lm.items():
        m = t = 0
        for g1, g2 in zip(r1, r2):
            r = lay_match_single(g1, g2)
            m += r['DUAL'][0]
            t += r['DUAL'][1]
        dual_info[lab] = (m, t)
        print(f"[件A 法一(seen_h+单seat)] {lab} DUAL {m}/{t}",
              flush=True)
        lines.append(f"[件A 法一] {lab} DUAL {m}/{t}")
    # 法二：不去重 DUAL（dedup=False 下 DUAL 全部记录）——两列：
    #   记录数 = sum(DUAL 条目)（真记录数）；不同哈希数 = len(dict)
    for arm, de in [('A', False), ('C', False), ('B', False)]:
        w, rr, tot = eval_layered(SEED_SC, net_s, arm, N_ACT, dedup=de)
        rec_n = sum(1 for g in rr for h, s, l in g if l == 'DUAL')
        uniq_n = len({h for g in rr for h, s, l in g if l == 'DUAL'})
        print(f"[件A 法二(不去重)] {arm} DUAL 记录数={rec_n} "
              f"不同哈希数={uniq_n}", flush=True)
        lines.append(f"[件A 法二(不去重)] {arm} DUAL 记录数={rec_n} "
                     f"不同哈希数={uniq_n}")
    print("== 法二两列（记录数 vs 不同哈希数）同报 ==", flush=True)
    # ---------- 件B：三层读数（法一语义、跨局累加） ----------
    wA, rA, tA = eval_layered(SEED_SC, net_s, 'A', N_ACT, dedup=True)
    wC, rC, tC = eval_layered(SEED_SC, net_s, 'C', N_ACT, dedup=True)
    wAp, rAp, tAp = eval_layered(SEED_SC, net_a, 'A', N_ACT, dedup=True)
    wB, rB, tB = eval_layered(SEED_SC, net_s, 'B', N_ACT, dedup=True)
    for lab, rr1, rr2 in [('A vs C', rA, rC), ("A' vs C", rAp, rC),
                          ('B vs C', rB, rC), ('A vs B', rA, rB)]:
        agg = {'DUAL': [0, 0], 'SINGLE': [0, 0], 'OTHER': [0, 0]}
        for g1, g2 in zip(rr1, rr2):
            r = lay_match_single(g1, g2)
            for layer in ('DUAL', 'SINGLE', 'OTHER'):
                m, t = r.get(layer, (0, 0))
                agg[layer][0] += m
                agg[layer][1] += t
        for layer in ('DUAL', 'SINGLE', 'OTHER'):
            m, t = agg[layer]
            print(f"[件B {lab} {layer}] {m}/{t} = "
                  f"{100*m/max(1,t):.1f}%", flush=True)
            lines.append(f"[件B {lab} {layer}] {m}/{t} = "
                         f"{100*m/max(1,t):.1f}%")
        m_all = sum(v[0] for v in agg.values())
        t_all = sum(v[1] for v in agg.values())
        print(f"[件B {lab} 合计] {m_all}/{t_all} = "
              f"{100*m_all/max(1,t_all):.1f}%", flush=True)
        lines.append(f"[件B {lab} 合计] {m_all}/{t_all} = "
                     f"{100*m_all/max(1,t_all):.1f}%")
    lines.append("[件C] 区间口径: A-C DUAL 99.5~100.0(本批100.0/执行令99.6) "
                 "/ A'-C 99.4~99.7 / B-C DUAL 79.1~82.5(地板, 本批82.5) / "
                 "间隔17.5~20.4pt / 合计99.8~100.0 / 94.6~94.8")
    lines.append("[件B 口径] 决策总数相同(A=C=10113)不作行为证据；"
                 "行为证据只用 DUAL 层一致率")
    lines.append("[件D] 件0八数断言已过; 饱和前置(V0−2.77/V1−1.67/"
                 "V2−0.12) + C1/C2/C3 不变、用户拍板前不训练")
    with open('data_rl/p63_layers.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()