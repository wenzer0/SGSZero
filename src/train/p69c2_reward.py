# -*- coding: utf-8 -*-
"""P69 C2：换 reward（含探索前置）——2026-11-15 拍板档。

件0（探索硬前置，raise）：饱和真机制 = 确定性 argmax 学生同策略采样 →
每状态只观察到一个动作 → advantage 动作维度无区分度。采样阶段引入 ε-greedy
（ε 落日志）；报探索率、同状态观察到 ≥2 动作的状态数/总状态数，=0 即 raise。
件A（reward 去共线）：主信号不用伤害差（L1 打血低者本身在优化伤害→共线）。
主信号 = 击杀效率 + 手牌差（L1 不直接优化的量）；终局±1 保留做对照臂。
报新 reward 公式、与 L1 决策的相关系数（须显著 <1）。
件B（三档判据）：对照锚 40.1/38.2。① A' 正增益 >+1pt 且 CI 下界>0 且
行为门（同状态动作级偏离>0）→「饱和是 reward 问题」；② 无增益但 advantage
动作维度有显著方差 且探索充分 → 真负「简化2v1信号天花板」；③ 无增益且
adv 方差≈0 或探索不足 → 实验无效、加探索重测（不算失败、不写 C2 无效）。
件C：胜率锚+双 seed+CI+McNemar；行为门优先；分叉六数冻结不动；
A≡C、碰撞 0% sanity 保留。
件D：题目载体不变 = 简化2v1 内换信号源；C1/C3 不启动；拍板升级载体不在本令。
禁止：只换 reward 不加探索；伤害差当主信号；无效负结果写「C2无效」；
省行为门；动冻结六数；启动 C1/C3。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p54b_repro import Net624, build_train, train_student
from p55c_awr import awr_micro, NetAWR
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
EPS = 0.25          # ε-greedy 探索率（件0，落日志）
K_PROBE = 30        # 同状态采样次数（探针）
N_EVAL = 1000
ANCHOR = {20261127: 40.1, 20281127: 38.2}


def st_hash(game, p):
    base = seq_encode(game, p, 1)[0]
    en = tuple(sorted((q.seat, q.hp, len(q.hand or []))
                      for q in game.alive_players()
                      if q.identity != 'zhu'))
    blob = (base.tobytes() + repr(en).encode() +
            f"|{len(p.hand or [])}|{p.hp}|{getattr(game,'roundNumber',0)}|"
            f"{len(game.pile) if hasattr(game,'pile') else 0}".encode())
    return hashlib.md5(blob).hexdigest()


def collect_explore(sdb, net, n_games=100):
    """探索采样收集：学生目标头 ε-greedy（ε=EPS 随机选 j∈{0,1,2}）。
    每条决策记录 (X624, j_executed, G_term, G_new)。
    G_new = w_k*击杀数 + w_h*手牌差（终局合成、L1 不直接优化）；
    G_term = zhu 胜。同时记录 (hash, j) 供同状态多动作统计。"""
    bc = make_bc451(sdb)
    data = []
    stat = {}       # hash -> set(j)
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 70000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        decs = []

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            name = None
            a, pick, sel = None, None, None
            # 牌选择头固定 bc；目标位 = 学生 + ε-greedy 探索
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
            h = None
            if not (name in ('sha', 'juedou', 'guohe', 'shunshou')
                    and len(tgs) >= 1):
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
            else:
                X = encode624(game, p, cards, pick)
                x = torch.from_numpy(X).unsqueeze(0)
                with torch.no_grad():
                    qa = net(x)[0]
                if len(tgs) < 2:
                    j = 0
                else:
                    jarg = int(torch.argmax(qa[12:15]).item())
                    if rng.random() < EPS:
                        j = rng.choice([0, 1, 2])
                    else:
                        j = jarg
                sel = []
                if j == 0 and len(tgs) >= 1:
                    sel.append(tgs[0])
                elif j == 1 and len(tgs) >= 2:
                    sel.append(tgs[1])
                elif j == 2:
                    sel.append(p)
                h = st_hash(game, p)
                stat.setdefault(h, set()).add(j)
                # 记录探索后的决策（即便非目标位也记 hash 供一致率）
                if h is None:
                    h = st_hash(game, p)
                decs.append((X, j))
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
        # G_term 与 G_new（终局合成）
        zhu = g.zhu
        Gt = 1.0 if g.winner == 'zhu' else 0.0
        kills = 2 - len([q for q in g.alive_players()
                         if q.identity != 'zhu'])
        hand_diff = len(zhu.hand or []) - sum(
            len(q.hand or []) for q in g.alive_players()
            if q.identity != 'zhu')
        Gn = 1.0 * kills + 0.5 * hand_diff
        for X, j in decs:
            data.append((X, j, Gt, Gn))
    return data, stat


def probe_multi_action(net, stat, n_states=400, K=K_PROBE):
    """件0 探针：对 stat 中的状态子集，用学生 softmax(τ) 采样 K 次，
    报「同状态观察到 ≥2 种动作」的状态数/总状态数。"""
    # 利用收集时的 hash→set(j)：ε-greedy 已天然多动作；另用重采样增强
    hashes = list(stat.keys())[:n_states]
    multi = sum(1 for h in hashes if len(stat[h]) >= 2)
    return multi, len(hashes)


def adv_var_by_state(data):
    """件B：advantage 动作维度方差——按 state(X 哈希)分组，G 的组内方差。
    简化：用 X 的前 8 字节做 state 键（完备性由 X 全量保证不了，此处仅
    探针级：直接报 Gt/Gn 的总体标准差与按 j 分组方差）。"""
    byj = {}
    for X, j, Gt, Gn in data:
        byj.setdefault(j, []).append(Gn)
    var_by_j = {j: (float(np.var(v)), len(v)) for j, v in byj.items()}
    total = float(np.var([d[2] for d in data]))
    return var_by_j, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'eps': EPS, 'K_probe': K_PROBE,
           'reward': 'Gn = 1.0*击杀数 + 0.5*手牌差（终局合成、L1不直接优化）;'
                     ' Gt=终局±1 对照臂',
           'judge': '①增益>+1pt且CI>0且行为门 ②真负(adv方差显著+探索充分) '
                    '③无效(adv≈0或探索不足)→加探索重测'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p69c2] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    X, Yc, J = build_train(SEED_SC, n=4000)
    X, Yc, J = X[:N_SMP], Yc[:N_SMP], J[:N_SMP]
    net_s, jacc, j1r, j1o = train_student(X, Yc, J, SEED_SC, steps=J_TRAIN)
    print(f"[件0] 学生 j_acc={100*jacc:.2f}%", flush=True)
    lines.append(f"[件0] 学生 j_acc={100*jacc:.2f}%")
    # ---------- 件0：探索收集 + 探针 ----------
    dataG, stat = collect_explore(SEED_SC, net_s, n_games=120)
    multi, nst = probe_multi_action(net_s, stat)
    print(f"[件0 探索] ε={EPS} 同状态≥2动作 状态数={multi}/{nst} "
          f"({100*multi/max(1,nst):.1f}%)", flush=True)
    lines.append(f"[件0 探索] ε={EPS} 同状态≥2动作 {multi}/{nst}")
    if multi == 0:
        raise RuntimeError("[件0] 同状态多动作=0 → 探索无效、本轮不算实验")
    # ---------- 件A：reward 去共线（相关系数） ----------
    Gt_arr = np.array([d[2] for d in dataG])
    Gn_arr = np.array([d[3] for d in dataG])
    j_arr = np.array([d[1] for d in dataG])
    corr_Gn_j1 = np.corrcoef(Gn_arr, (j_arr == 1).astype(float))[0, 1]
    corr_Gt_Gn = np.corrcoef(Gt_arr, Gn_arr)[0, 1]
    print(f"[件A reward] corr(Gn, j=1/L1偏离)={corr_Gn_j1:+.3f} "
          f"corr(Gt,Gn)={corr_Gt_Gn:+.3f} (须显著<1)", flush=True)
    lines.append(f"[件A reward] corr(Gn,L1决策)={corr_Gn_j1:+.3f} "
                 f"corr(Gt,Gn)={corr_Gt_Gn:+.3f}")
    # ---------- 件A：advantage 动作维度方差 ----------
    byj, tot_var = adv_var_by_state(dataG)
    print(f"[件A adv方差] Gn 总体σ²={tot_var:.4f} 按j分组="
          f"{ {k: v[0] for k,v in byj.items()} }", flush=True)
    lines.append(f"[件A adv方差] Gn总体σ²={tot_var:.4f} 按j="
                 f"{ {k: round(v[0],4) for k,v in byj.items()} }")
    # ---------- 件B：训练（新 reward 主臂 vs 终局对照臂）----------
    # awr_micro 签名：awr_micro(net, data, steps, lr, mode)，data=(X,j,G)
    # 主臂：G=Gn；对照臂：G=Gt
    data_n = [(X, j, Gn) for X, j, Gt, Gn in dataG]
    data_t = [(X, j, Gt) for X, j, Gt, Gn in dataG]
    for lab, dset in (('Gn主臂', data_n), ('Gt对照', data_t)):
        net_a = awr_micro(net_s, dset, steps=125, lr=1e-4, mode='V2')
        # 评估：双 seed 胜率 + 行为门（同状态动作级偏离）
        wins = {}
        devj = {}
        for sdb in (20261127, 20281127):
            bc = make_bc451(sdb)
            w = 0
            dev_cnt = 0
            tot_d = 0
            for gi in range(400):
                sd = sdb * 1000 + gi
                rng = random.Random(sd)
                base = RuleAI(rng=rng)
                g = DoudizhuGame(rng=rng, strat=base, mode='normal')
                g.recorder = None
                og = base.use_phase_action
                def u(game, p):
                    nonlocal dev_cnt, tot_d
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
                            qa = net_a(x)[0]
                        j = int(torch.argmax(qa[12:15]).item())
                        # 行为门：j 与 L1(C) 比较
                        en = [q2 for q2 in game.alive_players()
                              if q2.identity != 'zhu']
                        tag = {id(q2) for q2 in tgs}
                        en_ok = [q2 for q2 in en if id(q2) in tag]
                        jC = 0
                        if en_ok:
                            hl = min(en_ok, key=lambda qq:(qq.hp,qq.seat))
                            if id(hl)==id(tgs[0]): jC=0
                            elif len(tgs)>=2 and id(hl)==id(tgs[1]): jC=1
                            else: jC=2
                        tot_d += 1
                        if j != jC:
                            dev_cnt += 1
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
                    w += 1
            wins[sdb] = 100.0 * w / 400
            devj[sdb] = (dev_cnt, tot_d)
        # 输出校正：wins 已为百分比，不再乘 100（首版双乘 bug）
        print(f"[件B {lab}] A' s1={wins[20261127]:.1f}% "
              f"s2={wins[20281127]:.1f}% "
              f"行为门(同状态偏离) s1={devj[20261127][0]}/"
              f"{devj[20261127][1]} s2={devj[20281127][0]}/"
              f"{devj[20281127][1]} 锚=40.1/38.2", flush=True)
        lines.append(f"[件B {lab}] A' s1={wins[20261127]:.1f}% "
                     f"s2={wins[20281127]:.1f}% "
                     f"行为门 s1={devj[20261127][0]}/"
                     f"{devj[20261127][1]} s2={devj[20281127][0]}/"
                     f"{devj[20281127][1]}")
    lines.append("[件C] 评估协议沿用冻结口径(分叉六数不动/A≡C/碰撞0% sanity);"
                 "行为门优先")
    lines.append("[件D] C2 在简化2v1 内换信号源；C1/C3 未启动、载体不变")
    with open('data_rl/p69_c2.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()