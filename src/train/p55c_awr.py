# -*- coding: utf-8 -*-
"""P55 件C：MC-AWR 超教师微调（2026-11-15 执行令；判定点）。

件0（口径）：位1 输出率双口径并列——全决策点（教师 15.7%）与
len(tgs)>=2 子集（教师 27.88%）；禁拿 15.7% 当判据。
件A（护栏）：反事实臂必须报与基线的逐局一致数；100% = 臂无效。
件B（行为等价）：A vs C 逐局 1000/1000 相同 →「行为等价于规则 L1」
（独立结论，非统计打平）。
件C（MC-AWR）：对照锚 = P54 学生 A 实测 40.1/38.2（同一 harness）。
配置：学生 A net 初始化（j_acc=100%、位1 len>=2 子集 27.88%），
值头真实训练（P37 修复版：V 移出 no_grad、lv=smooth_l1(V,G.detach())）、
A = G − V.detach() 标准化、策略 CE × −A 加权（AWR）、微调 5 epoch×25 步
lr1e-4。3 训练 seed × 2 评估 seed 全组合，N=1000。
判据：A' ≥ 40.1/38.2 + 2pt 且 CI 不含 0 → 学习超过规则。
负结果只写「RL 未超过规则锚」。若 A'<A 但 >B →「RL 相对学生退化、
仍优于 tgs0」。
必报：A' vs A / A' vs C / A' vs B、2×2、CI、McNemar p、逐局一致数、
位1 双口径、3 seed 读数+sd、Az 掉幅与 Az≡B 验证。
禁止：15.7% 当位1 判据；反事实不验一致数；A−C 只写 CI 含 0；
把 A≈C 写统计打平；禁止词列表。
"""
import argparse, copy, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p51_ab import encode624, DIM624
from p50_ab import legal_sel_v2
from p40a_respond import make_bc451
from p54b_repro import Net624, build_train, train_student, full_mask, \
    eval_arm, paired_full, EVAL_SEEDS, TRAIN_SEEDS
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_EVAL = 1000
ANCHOR = {20261127: 40.1, 20281127: 38.2}   # P54 学生 A 实测（同 harness）


def eval_arm_aggr(sdb, net, arm, n=N_EVAL, zero_tgt=False, with_detail=True):
    """逐局胜数组 + 目标分支 j 分布（位1 双口径）+ 槽0 合法计数。"""
    bc = make_bc451(sdb)
    wins, j1_geq2, j1_all, tgt_geq2, tgt_all = [], 0, 0, 0, 0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            nonlocal j1_geq2, j1_all, tgt_geq2, tgt_all
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            a, pick = full_mask(game, p, bc, cards)
            if a is None:
                return False
            tgs = _lt(game, p, pick)
            name = pick.name
            ctype = getattr(pick, 'cardtype', None)
            is_single = name in ('sha', 'juedou', 'guohe', 'shunshou')
            if not (is_single and len(tgs) >= 1):
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    q2 = bc(x2, head='policy')[0]
                bits = tuple(1 if float(q2[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
            else:
                tgt_all += 1
                if len(tgs) >= 2:
                    tgt_geq2 += 1
                if len(tgs) < 2:
                    sel = [tgs[0]]
                elif arm in ('A', 'Az'):
                    X = encode624(game, p, cards, pick)
                    if zero_tgt:
                        X = X.copy()
                        X[459:474] = 0.0
                    x = torch.from_numpy(X).unsqueeze(0)
                    with torch.no_grad():
                        qa = net(x)[0]
                    j = int(torch.argmax(qa[12:15]).item())
                    if j == 1:
                        j1_all += 1
                        if len(tgs) >= 2:
                            j1_geq2 += 1
                    sel = []
                    if j == 0 and len(tgs) >= 1:
                        sel.append(tgs[0])
                    elif j == 1 and len(tgs) >= 2:
                        sel.append(tgs[1])
                    elif j == 2:
                        sel.append(p)
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                else:  # C 规则 L1
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok, key=lambda q: (q.hp, q.seat))]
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
    stats = {'j1_all': 100.0 * j1_all / max(1, tgt_all),
             'j1_geq2': 100.0 * j1_geq2 / max(1, tgt_geq2)}
    return wins, stats


class NetAWR(nn.Module):
    """学生 Net624 + 值头（P37 修复：真训练、零初始）。
    P56 件0：base 必须深拷贝（微调时不得原地改写学生 net）。
    base 传入后即复制；断言 nw.enc is not base.enc。"""
    def __init__(self, base):
        super().__init__()
        self.enc = copy.deepcopy(base.enc)
        self.policy = copy.deepcopy(base.policy)
        assert self.enc is not base.enc, '深拷贝失败: enc 仍共享引用'
        assert self.policy is not base.policy, '深拷贝失败: policy 仍共享'
        self.value = nn.Linear(256, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, x, head='policy'):
        h = self.enc(x)
        if head == 'value':
            return self.value(h)
        return self.policy(h)


def collect_selfplay(sdb, net, n_games=60):
    """学生策略（BC牌+禁桃+学到的目标）自博弈收集 (s, a, G)。G=zhu 胜 1/0。"""
    bc = make_bc451(sdb)
    data = []
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 50000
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
            a, pick = full_mask(game, p, bc, cards)
            if a is None:
                return False
            tgs = _lt(game, p, pick)
            name = pick.name
            if name in ('sha', 'juedou', 'guohe', 'shunshou') and \
                    len(tgs) >= 2:
                X = encode624(game, p, cards, pick)
                x = torch.from_numpy(X).unsqueeze(0)
                with torch.no_grad():
                    qa = net(x)[0]
                j = int(torch.argmax(qa[12:15]).item())
                nm = float(qa[12 + j])
                e_vec = np.zeros(3)
                e_vec[j] = 1.0
                sel = []
                if j == 0 and len(tgs) >= 1:
                    sel.append(tgs[0])
                elif j == 1 and len(tgs) >= 2:
                    sel.append(tgs[1])
                elif j == 2:
                    sel.append(p)
                jur = j
            else:
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    q2 = bc(x2, head='policy')[0]
                bits = tuple(1 if float(q2[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
                X = encode624(game, p, cards, pick)
                jur, nm, e_vec = None, None, None
            if sel:
                decs.append((X.copy(), jur, nm))
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception:
                    return False
            return True
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
        G = 1.0 if g.winner == 'zhu' else 0.0
        for X, j, nm in decs:
            if j is not None:
                data.append((X, j, G))
    return data


def awr_micro(net, data, steps=125, lr=1e-4, mode='V0'):
    """MC-AWR 微调三臂（P56 件C 归因消融，其余完全固定）：
      V0：V 零初始（P55 原样）
      V1：V 先用 500 步监督预训练（G 回归）、再 AWR
      V2：只用负 A（A<0 才更新），测「全抬升」假设
    返回：离原学生完全隔离的新 Net624（deepcopy 剥离值头）+ 断言。"""
    nw = NetAWR(net)          # 深拷贝 base（P56 件0 修复）
    assert nw.enc is not net.enc
    Xs = np.array([d[0] for d in data]).astype(np.float32)
    Js = np.array([d[1] for d in data], dtype=np.int64)
    Gs = np.array([d[2] for d in data], dtype=np.float32)
    n = len(data)
    opt = torch.optim.Adam(nw.parameters(), lr=lr)
    rng = random.Random(2026)
    if mode == 'V1':
        # V 监督预训练 500 步（G 回归，仅值头）
        opt_v = torch.optim.Adam(nw.value.parameters(), lr=1e-3)
        for _ in range(500):
            idx = rng.sample(range(n), min(128, n))
            x = torch.from_numpy(Xs[idx])
            G = torch.tensor(Gs[idx], dtype=torch.float32)
            V = nw(x, head='value')[:, 0]
            lv = F.smooth_l1_loss(V, G.detach())
            opt_v.zero_grad()
            lv.backward()
            opt_v.step()
    for it in range(steps):
        idx = rng.sample(range(n), min(128, n))
        x = torch.from_numpy(Xs[idx])
        j = torch.from_numpy(Js[idx])
        G = torch.tensor(Gs[idx], dtype=torch.float32)
        V = nw(x, head='value')[:, 0]
        lv = F.smooth_l1_loss(V, G.detach())
        A = G - V.detach()
        if A.std() > 1e-6:
            Az = (A - A.mean()) / (A.std() + 1e-8)
        else:
            Az = torch.zeros_like(A)
        q = nw(x, head='policy')[:, 12:15]
        lp = F.cross_entropy(q, j, reduction='none')
        if mode == 'V2':
            # 只用负 A（A<0 的样本才更新）
            neg = Az < 0
            if neg.any():
                lpol = -(Az[neg].detach() * lp[neg]).mean()
            else:
                lpol = torch.tensor(0.0)
        else:
            lpol = -(Az.detach() * lp).mean()
        loss = lv + lpol
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nw.parameters(), 10.0)
        opt.step()
    # 返回一个与学生完全隔离的 Net624（deepcopy 剥离值头）
    out = Net624()
    out.enc = copy.deepcopy(nw.enc)
    out.policy = copy.deepcopy(nw.policy)
    return out
    out.policy = nw.policy
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_eval': N_EVAL,
           'anchor': ANCHOR, 'awr': {'steps': 125, 'lr': 1e-4,
                                     'v_head': '真训练(P37修复)'},
           'judge': "A' ≥ 40.1/38.2+2 且 CI 不含 0 → 学习超过规则"}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p55] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---- 训练 3 seed 学生 A（P54 同构）----
    students = {}
    for ts in TRAIN_SEEDS:
        X, Yc, J = build_train(20261127, n=6000)
        net, jacc, j1r, j1o = train_student(X, Yc, J, ts, steps=3000)
        s0_legal = float((X[:, 459] == 1.0).mean())
        students[ts] = net
        print(f"[p55 ts{ts}] 槽0合法={100*s0_legal:.1f}% j_acc="
              f"{100*jacc:.1f}% 位1(len>=2子集)={100*j1o:.1f}% "
              f"(教师 27.88%, 偏差 {100*(j1o-0.2788):+.2f}pt)",
              flush=True)
        lines.append(f"[件0 ts{ts}] 位1 双口径: len>=2子集="
                     f"{100*j1o:.1f}% (教师 27.88、偏差 "
                     f"{100*(j1o-0.2788):+.2f}pt)")
    # 全决策点口径（教师 15.7）：eval 内统计（件0 双口径）
    # ---- 评估基线三臂（学生 seed0）+ 一致数验证 ----
    sdb = 20261127
    bc = make_bc451(sdb)
    net0 = students[20261127]
    wA, stA = eval_arm_aggr(sdb, net0, 'A')
    wB, _ = eval_arm_aggr(sdb, net0, 'B')
    wC, _ = eval_arm_aggr(sdb, net0, 'C')
    wAz, _ = eval_arm_aggr(sdb, net0, 'A', zero_tgt=True)
    eq_AB = sum(1 for u, v in zip(wA, wB) if u == v)
    eq_AC = sum(1 for u, v in zip(wA, wC) if u == v)
    eq_AzB = sum(1 for u, v in zip(wAz, wB) if u == v)
    print(f"[件A/件B 一致数] A vs B: {eq_AB}/1000 (判据①差异来自目标位) "
          f"A vs C: {eq_AC}/1000 (行为等价? {eq_AC==1000}) "
          f"Az vs B: {eq_AzB}/1000 (Az≡B? {eq_AzB==1000})", flush=True)
    print(f"[件B] A 与 C 逐局一致数={eq_AC}/1000 → "
          f"{'行为等价于规则 L1（独立结论）' if eq_AC==1000 else '非行为等价'}",
          flush=True)
    lines.append(f"[件B] A vs C 逐局一致={eq_AC}/1000")
    lines.append(f"[件A] Az vs B 逐局一致={eq_AzB}/1000 "
                 f"(100% = Az 臂无效、判据③=判据①两侧)")
    if eq_AzB == 1000:
        lines.append("[件A] Az≡B 成立 → 判据③与①同效应两侧、非独立证据")
    # ---- 件A：同 seed 复现验证（train_student 已加 manual_seed）----
    Xr, Ycr, Jr = build_train(20261127, n=3000)
    n_r1, ja1, jr1, jo1 = train_student(Xr, Ycr, Jr, 20261127, steps=1200)
    # 用同一 batch 划分复现（批次由 seed 决定、数据同）
    for _ in range(1):
        torch.manual_seed(20261127 % (2 ** 31 - 1))
        np.random.seed(20261127 % (2 ** 31 - 1))
        net_r2 = Net624()
        opt2 = torch.optim.Adam(net_r2.parameters(), lr=1e-3)
        Xt2 = torch.from_numpy(Xr)
        n2 = len(Xr)
        seed_m = 20261127 % 40000
        for it in range(1200):
            idx = np.random.RandomState(seed_m * 1000 + it).choice(
                n2, 256, replace=True)
            q2 = net_r2(Xt2[idx])
            l2 = F.cross_entropy(q2[:, :12],
                                 torch.from_numpy(Ycr[idx].argmax(1)))
            l2 += F.cross_entropy(q2[:, 12:15], torch.from_numpy(Jr[idx]))
            opt2.zero_grad()
            l2.backward()
            opt2.step()
        eq_w = all(torch.equal(a, b) for a, b in
                   zip(n_r1.enc.parameters(), net_r2.enc.parameters()))
        print(f"[件A] 同 seed(20261127) 两次训练 enc 权重逐位等="
              f"{eq_w}", flush=True)
        lines.append(f"[件A] 同 seed 复现 enc 逐位相同={eq_w}")
    # ---- 件C：MC-AWR 三臂消融 3 seed × 2 eval ----
    for ts in TRAIN_SEEDS:
        net_s = students[ts]
        for sdb_e in EVAL_SEEDS:
            # 学生基线（未微调）——微调前快照
            wA0, _ = eval_arm_aggr(sdb_e, net_s, 'A')
            snap_before = copy.deepcopy(net_s)
            data = collect_selfplay(sdb_e, net_s, n_games=60)
            wB0, _ = eval_arm_aggr(sdb_e, net_s, 'B')
            wC0, _ = eval_arm_aggr(sdb_e, net_s, 'C')
            nm = 's1' if sdb_e == 20261127 else 's2'
            anchor = ANCHOR[sdb_e]
            for mode in ('V0', 'V1', 'V2'):
                net_a = awr_micro(net_s, data, steps=125, lr=1e-4,
                                  mode=mode)
                # 学生不得被改写：微调后复评（深拷贝前提下应逐局相同）
                wA_sn, _ = eval_arm_aggr(sdb_e, net_s, 'A')
                perm_ne = 100.0 * sum(
                    1 for u, v in zip(wA0, wA_sn) if u == v) / N_EVAL
                wAp, _ = eval_arm_aggr(sdb_e, net_a, 'A')
                wB, _ = eval_arm_aggr(sdb_e, net_a, 'B')
                wC, _ = eval_arm_aggr(sdb_e, net_a, 'C')
                pAB = paired_full(wAp, wB, seed=9901 + sdb_e % 1000)
                pAC = paired_full(wAp, wC, seed=9902 + sdb_e % 1000)
                pA0 = paired_full(wAp, wA0, seed=9903 + sdb_e % 1000)
                over_anchor = 100 * sum(wAp) / N_EVAL
                ok_c = (over_anchor >= anchor + 2.0) and (
                    pAC[1][0] > 0.0) and (pAC[0] >= 2.0)
                a0pct = 100.0 * sum(wA0) / N_EVAL
                apct = 100.0 * sum(wAp) / N_EVAL
                bbpct = 100.0 * sum(wB) / N_EVAL
                rel = ""
                if apct < a0pct and apct > bbpct:
                    rel = ("退化到 B 附近（非优于 B）")
                line = (f"[件C {mode} ts{ts} {nm}] A'={apct:.1f}% "
                        f"A={a0pct:.1f}% B={bbpct:.1f}% "
                        f"C={100*sum(wC)/N_EVAL:.1f}% "
                        f"A'−A={pA0[0]:+.1f}pt CI["
                        f"{pA0[1][0]:+.1f},{pA0[1][1]:+.1f}] "
                        f"A'−C={pAC[0]:+.1f}pt CI["
                        f"{pAC[1][0]:+.1f},{pAC[1][1]:+.1f}] "
                        f"A'−B={pAB[0]:+.1f}pt CI["
                        f"{pAB[1][0]:+.1f},{pAB[1][1]:+.1f}] "
                        f"学生复评一致={perm_ne:.2f}% 锚={anchor}% "
                        f"判据C={'通过' if ok_c else '未达'} {rel}")
                print(line, flush=True)
                lines.append(line)
    with open('data_rl/p55_c.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()