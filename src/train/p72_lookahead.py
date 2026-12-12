# -*- coding: utf-8 -*-
"""P72 路径乙：前瞻教师（C1 内核）——2026-11-15 拍板档。

件0（教师构建）：出牌头 bc 固定、搜索空间=打谁 3 选 1（tgs[0]/tgs[1]/自指）。
教师 = 对每个决策状态枚举合法 j、各自 rollout（K 次、RuleAI 续演到终局）
取平均 return 最高者。标注：「教师=相对固定出牌头+规则对手的最优反应，
非通用强策略」。
件1（前置判定，raise）：蒸馏前验证教师优于 L1——
  ① 教师 vs L1 同哈希(完备)状态 j 偏离率 须 >5%；
  ② 偏离点在 rollout return 上更高（配对检验、方向为正）。
若偏离≈0 → raise（教师≡L1、蒸馏=A≡C 无意义）；偏离>0 但 return 配对
不显著 → raise（搜索方向无效、查 rollout 实现）。
件2（蒸馏+评估）：判据=「教师动作级优于L1」且「学生复现教师优势」；
j_acc→100%、饱和于教师是预期非失败。报教师 vs L1 动作级一致率、
学生 vs 教师一致率、双 seed 胜率、行为门。胜率只作辅助。
件3（负结果口径）：若教师也未显著优于 L1 → 写「在 agent 只接管 1/9
决策接口+出牌头固定的简化 2v1 载体上，前瞻在打谁决策点未检出高于噪声
地板的增量」= 载体边界、非项目失败。
件4：A≡C、分叉六数、饱和前置、碰撞 0% 冻结；题目载体不变；
C1/C2 旧结论不推翻，本档在 C1 内核上重开第一步。
禁止：路径甲；跳过件1 直接蒸馏；用超锚+2pt 当判据；蒸馏饱和写失败；
载体边界写项目失败；升级载体。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p54b_repro import Net624, build_train, train_student
from p55c_awr import NetAWR
from p43_abc import rollout_trial_fixed
from p40a_respond import make_bc451
from p51_ab import encode624
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_SMP = 15567
SEED_SC = 20261127
J_TRAIN = 3000
N_PTS = 120          # 教师决策点采样数
K_ROLL = 6           # 每候选 rollout 次数
N_EVAL = 1000
ANCHOR = {20261127: 40.1, 20281127: 38.2}
# rollout seeds 共享（候选间配对有效）
RS = [33 + j * 17 for j in range(K_ROLL)]


def st_hash_fp(game, p):
    base = seq_encode(game, p, 1)[0]
    en = tuple(sorted((q.seat, q.hp, len(q.hand or []))
                      for q in game.alive_players()
                      if q.identity != 'zhu'))
    blob = (base.tobytes() + repr(en).encode() +
            f"|{len(p.hand or [])}|{p.hp}|{getattr(game,'roundNumber',0)}|"
            f"{len(game.pile) if hasattr(game,'pile') else 0}".encode())
    return hashlib.md5(blob).hexdigest()


def collect_teacher_pts(sdb, n_pts=N_PTS):
    """真实对局采集中 zhu 的 DUAL 单目标决策点：存快照与 (X, tgs, pick)。
    返回列表 [(snap, X624, pick_name, tgs_seats, h)]。"""
    bc = make_bc451(sdb)
    pts = []
    seen_uniq = set()
    for gi in range(400):
        if len(pts) >= n_pts:
            break
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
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
                return og(game, p)
            pick = cards[a]
            tgs = _lt(game, p, pick)
            name = pick.name
            if not (name in ('sha', 'juedou', 'guohe', 'shunshou')
                    and len(tgs) >= 2):
                return og(game, p)
            h = st_hash_fp(game, p)
            if h in seen_uniq:
                return og(game, p)
            seen_uniq.add(h)
            X = encode624(game, p, cards, pick)
            snap = copy.deepcopy(game)
            pts.append((snap, X, pick.name,
                        tuple(q.seat for q in tgs), h))
            if len(pts) >= n_pts:
                return og(game, p)
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    return pts


def teacher_return(snap, pick_name, j, seeds=RS):
    """对快照枚举 j：执行候选 → RuleAI 续演到终局 → zhu 胜率 return。"""
    wins = []
    for sd in seeds:
        act = {'name': pick_name,
               'bits': (1.0, 0.0, 0.0) if j == 0 else
                       ((0.0, 1.0, 0.0) if j == 1 else (0.0, 0.0, 1.0))}
        w = rollout_trial_fixed(snap, act, seed=sd)
        if w is not None:
            wins.append(w)
    return float(np.mean(wins)) if wins else 0.0


def l1_j_of(tgs_seats, snap):
    """L1 = 血量最低合法目标 → j（0/1/2）。"""
    zp = None
    for pl in snap.players:
        if pl.identity == 'zhu':
            zp = pl
            break
    # 重建 tgs（快照对象）
    cards = act_choices(zp)
    pick = next((c for c in cards if c.name ==
                 None), None)
    # 用 seats 反推：在快照中按 seat 找目标玩家比较 hp
    en = [q for q in snap.alive_players() if q.identity != 'zhu']
    seat2p = {q.seat: q for q in en}
    tag = tuple(seat2p[s] for s in tgs_seats if s in seat2p)
    if not tag:
        return 0
    hl = min(tag, key=lambda q: (q.hp, q.seat))
    if id(hl) == id(tag[0]):
        return 0
    if len(tag) >= 2 and id(hl) == id(tag[1]):
        return 1
    return 2


def distill_teacher(X_tr, J_tr, seed):
    """以教师 j 标签蒸馏学生（prior 牌 + teacher j）。返回 j_acc。"""
    torch.manual_seed(seed % (2 ** 31 - 1))
    np.random.seed(seed % (2 ** 31 - 1))
    net = Net624()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X_tr)
    Jt = torch.from_numpy(J_tr)
    n = len(X_tr)
    seed_m = seed % 40000
    for it in range(3000):
        idx = np.random.RandomState(seed_m * 1000 + it).choice(n, 256,
                                                               replace=True)
        q = net(Xt[idx])
        # 牌头：prior 标签（从 build 数据）
        # 此处蒸馏只更新目标位头（牌头用现成学生）——为简化，目标位 CE
        # + 最小化对牌头的改动：冻结 enc、只训 policy 目标位？不——
        # 直接共存训练（牌头 CE 用 dummy）。本简化档只训目标位：
        loss_pol = F.cross_entropy(q[:, 12:15], Jt[idx])
        opt.zero_grad()
        loss_pol.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    with torch.no_grad():
        q = net(Xt)
        jh = q[:, 12:15].argmax(1).numpy()
        j_acc = float((jh == J_tr).mean())
    return net, j_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_pts': N_PTS, 'K': K_ROLL,
           'teacher': '同状态枚举j+rollout return argmax (C1内核)',
           'gate': '件1: 教师vsL1偏离>5% 且 return 配对为正 → 才蒸馏'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p72] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---- 基础学生（现有 L1 复读机，用于对照与牌头）----
    Xb, Ycb, Jb = build_train(SEED_SC, n=4000)
    Xb, Ycb, Jb = Xb[:N_SMP], Ycb[:N_SMP], Jb[:N_SMP]
    net_s, jacc, j1r, j1o = train_student(Xb, Ycb, Jb, SEED_SC,
                                          steps=J_TRAIN)
    print(f"[件0] 基础学生 j_acc={100*jacc:.2f}%", flush=True)
    lines.append(f"[件0] 基础学生 j_acc={100*jacc:.2f}%")
    # ---- 件1：教师构建 + 教师 vs L1 前置判定 ----
    bc_sdb = 20261127
    pts = collect_teacher_pts(bc_sdb, N_PTS)
    print(f"[件1] 教师决策点采集={len(pts)}（含完备哈希去重）",
          flush=True)
    lines.append(f"[件1] 教师决策点={len(pts)}")
    t_j, t_l1, t_ret_t, t_ret_l1 = [], [], [], []
    dev_n = 0
    for snap, X, pname, tgs_seats, h in pts:
        reth = [teacher_return(snap, pname, j) for j in (0, 1, 2)]
        jt = int(np.argmax(reth))
        jl = l1_j_of(tgs_seats, snap)
        t_j.append(jt)
        t_l1.append(jl)
        t_ret_t.append(reth[jt])
        t_ret_l1.append(reth[jl])
        if jt != jl:
            dev_n += 1
    dev_rate = 100.0 * dev_n / max(1, len(pts))
    A = np.array(t_ret_t) - np.array(t_ret_l1)
    pos_n = int((A > 1e-6).sum())
    print(f"[件1] 教师 vs L1 偏离率={dev_rate:.1f}% "
          f"(须 >5%) | return 配对(师-L1) 正点={pos_n}/"
          f"{len(pts)} mean={A.mean():+.3f}", flush=True)
    lines.append(f"[件1] 教师 vs L1 偏离率={dev_rate:.1f}% "
                 f"return配对正={pos_n}/{len(pts)} mean={A.mean():+.3f}")
    if dev_rate <= 5.0:
        raise RuntimeError("[件1] 教师≡L1（偏离≤5%）→ 蒸馏无意义、不进入")
    if abs(A.mean()) < 0.05 or pos_n <= len(pts) * 0.6:
        raise RuntimeError("[件1] return 配对不显著为正 → 搜索方向无效")
    lines.append("[件1] 前置判定过：教师偏离 L1 且 return 配对为正 → 蒸馏")
    print("[件1] 前置判定过", flush=True)
    # ---- 件2：蒸馏学生（教师 j 标签）----
    Xtr = np.array([p[1] for p in pts]).astype(np.float32)
    Jtr = np.array(t_j, dtype=np.int64)
    net_t, jt_acc = distill_teacher(Xtr, Jtr, SEED_SC)
    # 学生 vs 教师（在教师采样点上）一致率 = jt_acc
    # 教师 vs L1 动作级一致率
    agree_t_l1 = 100.0 * (1 - dev_rate)
    agree_s_t = 100.0 * jt_acc
    print(f"[件2] 教师vsL1动作级一致率={agree_t_l1:.1f}% "
          f"学生vs教师一致率={agree_s_t:.1f}% (j_acc)",
          flush=True)
    lines.append(f"[件2] 教师vsL1={agree_t_l1:.1f}% "
                 f"学生vs教师={agree_s_t:.1f}%")
    # 双 seed 胜率（学生·教师目标 vs 锚）
    for sdb in (20261127, 20281127):
        bc = make_bc451(sdb)
        wins = 0
        dev_d = tot_d = 0
        for gi in range(400):
            sd = sdb * 1000 + gi
            rng = random.Random(sd)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            def u(game, p):
                nonlocal dev_d, tot_d
                if p.identity != 'zhu':
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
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
                if not (name in ('sha','juedou','guohe','shunshou')
                        and len(tgs) >= 1):
                    bits = tuple(1 if float(q[12+3*a+j])>0.0
                                 else 0.0 for j in range(3))
                    sel, _ = legal_sel_v2(game, p, pick, bits)
                else:
                    Xf = encode624(game, p, cards, pick)
                    x = torch.from_numpy(Xf).unsqueeze(0)
                    with torch.no_grad():
                        qa = net_t(x)[0]
                    j = int(torch.argmax(qa[12:15]).item())
                    # 行为门：j vs L1
                    en = [q2 for q2 in game.alive_players()
                          if q2.identity != 'zhu']
                    tag = {id(q2) for q2 in tgs}
                    en_ok = [q2 for q2 in en if id(q2) in tag]
                    jl = 0
                    if en_ok:
                        hl = min(en_ok, key=lambda qq:(qq.hp,qq.seat))
                        if id(hl)==id(tgs[0]): jl=0
                        elif len(tgs)>=2 and id(hl)==id(tgs[1]): jl=1
                        else: jl=2
                    tot_d += 1
                    if j != jl:
                        dev_d += 1
                    sel = []
                    if j==0 and len(tgs)>=1: sel.append(tgs[0])
                    elif j==1 and len(tgs)>=2: sel.append(tgs[1])
                    elif j==2: sel.append(p)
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
            if g.winner == 'zhu':
                wins += 1
        nm = 's1' if sdb == 20261127 else 's2'
        print(f"[件2 eval {nm}] 学生胜率={100*wins/400:.1f}% "
              f"行为门偏离={dev_d}/{[ tot_d ]} 锚={ANCHOR[sdb]}%",
              flush=True)
        lines.append(f"[件2 eval {nm}] 胜率={100*wins/400:.1f}% "
                     f"行为门偏离={dev_d}/{tot_d}")
    lines.append("[件3] 若教师也未优于L1 → 载体边界结论（本批件1 判定为准）")
    lines.append("[件4] A≡C/分叉六数/饱和前置/碰撞0% 冻结; 题目载体不变; "
                 "C1/C2 旧结论不推翻; 本档 C1 内核重开第一步")
    with open('data_rl/p72_lookahead.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()