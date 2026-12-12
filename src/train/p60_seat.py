# -*- coding: utf-8 -*-
"""P60 指标升级（2026-11-15 执行令）：同状态对齐 + target seat 口径。

件0（分子分母断言，硬前置）：act_agree 返回 (rate, agr, tot)、assert
agr<=tot；打印统一 agr/tot；落盘后正则解析所有 a/b 并断言 a<=b。
件A（同状态对齐）：弃 zip 按位置配对——每步记录状态哈希（seq_encode
bytes → md5），只在两臂到达同一哈希时比较该步选择；报「有共同状态的
局数 / 总局数」。
件B（指标升级）：比较对象 = 实际选中的目标 seat（j=0 在不同局面指向
不同目标）——seat 口径在目标顺序变化时不失真。
先决复算参考：A vs C 1644/1650=99.6%、A' vs C 1638/1645=99.6%、
B vs C 1126/1285=87.6%（地板）、A vs B 1127/1284=87.8%。
件C：行为等价/零不一致对永久禁用、一律动作级一致率 + B vs C 地板；
件B 饱和前置、C1/C2/C3 待用户拍板不训练。
禁止：zip 按位置配对跨局面；分子>分母；j 索引代替 seat；grep 字段名
当值校验。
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
    """同状态指纹：seq_encode bytes → md5。"""
    s = seq_encode(game, p, 1)[0]
    return hashlib.md5(s.tobytes()).hexdigest()


def eval_seat_seq(sdb, net, arm, n=N_ACT):
    """逐局记录 (状态哈希 → 选中目标 seat, 决策王牌名)。"""
    bc = make_bc451(sdb)
    all_rows = []      # 每局 [ (h, seat, acttype) ... ]
    wins = []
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
            if not (name in ('sha', 'juedou', 'guohe', 'shunshou') and
                    len(tgs) >= 1):
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
                if sel:
                    t0 = sel[0]
                    seat = t0.seat if t0 is not p else -1
                    rows.append((h, seat, name))
            else:
                if len(tgs) < 2:
                    sel = [tgs[0]]
                    rows.append((h, tgs[0].seat, name))
                elif arm in ('A', 'Az'):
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
                    rows.append((h, (sel[0].seat if sel else -1), name))
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                    rows.append((h, (tgs[0].seat if sel else -1), name))
                else:  # C：规则 L1
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok, key=lambda q: (q.hp, q.seat))]
                    rows.append((h, (sel[0].seat if sel else -1), name))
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
    return wins, all_rows


def state_align_match(r1, r2):
    """同状态哈希对齐：仅在两臂都到达同一哈希的步骤比较 seat。
    返回 (match, tot, 共态局数, 总局数)。"""
    m1 = {h: seat for h, seat, _ in r1}
    m2 = {h: seat for h, seat, _ in r2}
    m1n = {h: (seat, act) for h, seat, act in r1}
    m2n = {h: (seat, act) for h, seat, act in r2}
    common = set(m1) & set(m2)
    match = tot = 0
    for h in common:
        s1, s2 = m1[h], m2[h]
        tot += 1
        if s1 == s2:
            match += 1
    return match, tot, len(common), len(set(m1) | set(m2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_smp': N_SMP, 'N_act': N_ACT,
           'metric': 'target-seat + 同状态哈希对齐',
           'ref': 'A-C 99.6/ A1-C 99.6/ B-C 87.6/ A-B 87.8(%)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p60] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # 学生
    X, Yc, J = build_train(SEED_SC, n=4000)
    X, Yc, J = X[:N_SMP], Yc[:N_SMP], J[:N_SMP]
    net_s, jacc, j1r, j1o = train_student(X, Yc, J, SEED_SC, steps=J_TRAIN)
    data = collect_selfplay(SEED_SC, net_s, n_games=60)
    net_a = awr_micro(net_s, data, steps=125, lr=1e-4, mode='V2')
    print(f"[件0] 学生 j_acc={100*jacc:.2f}% 位1输出={100*j1o:.2f}%",
          flush=True)
    lines.append(f"[件0] 学生 j_acc={100*jacc:.2f}% 位1输出={100*j1o:.2f}%")
    wA, rA = eval_seat_seq(SEED_SC, net_s, 'A')
    wC, rC = eval_seat_seq(SEED_SC, net_s, 'C')
    wAp, rAp = eval_seat_seq(SEED_SC, net_a, 'A')
    wB, rB = eval_seat_seq(SEED_SC, net_s, 'B')
    pairs = [('A vs C', rA, rC), ("A' vs C", rAp, rC),
             ('B vs C(地板)', rB, rC), ('A vs B', rA, rB)]
    res = {}
    for lab, rr1, rr2 in pairs:
        match = tot = common = total = 0
        for g1, g2 in zip(rr1, rr2):
            m, t, c, tt = state_align_match(g1, g2)
            match += m
            tot += t
            common += c
            total += tt
        # 件0：分子分母断言
        assert match <= tot, f"{lab}: match={match} > tot={tot}"
        rate = 100.0 * match / max(1, tot)
        res[lab] = (match, tot, rate, common, total)
        print(f"[件A {lab}] {match}/{tot}={rate:.1f}% "
              f"(共态 {common}/{total})", flush=True)
        lines.append(f"[件A {lab}] {match}/{tot}={rate:.1f}% "
                     f"(共态 {common}/{total})")
    # 件0：落盘后正则解析所有 a/b 并断言 a<=b
    with open('data_rl/p60_seat.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    txt = open('data_rl/p60_seat.log', encoding='utf-8').read()
    fracs = re.findall(r'(\d+)/(\d+)=', txt)
    bad = [(a, b) for a, b in fracs if int(a) > int(b)]
    line_chk = f"[件0 断言] 正则解析 {len(fracs)} 个 a/b：分子>分母 = {bad}"
    print(line_chk, flush=True)
    lines.append(line_chk)
    if bad:
        raise RuntimeError(f"分子>分母: {bad}")
    lines.append("[件C] 行为等价/零不一致对禁用; 一律动作级一致率 + B vs C "
                 "地板(87.6%); 饱和前置保留; C1/C2/C3 待用户拍板不训练")
    with open('data_rl/p60_seat.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()