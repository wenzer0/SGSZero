# -*- coding: utf-8 -*-
"""P70 C2 重设计：advantage-weighted AWR（2026-11-15 执行令）。

件0：Gt 对照臂是决定性证据——同 reward(P56 终局±1)+V2 从 −0.12→23.8%（崩
16pt）、唯一变量=探索采样 → 崩盘 100% 来自探索、reward 效应未被测到。
件A（机制确证）：collect_explore ε=0.25 随机 j 进 decs.append((X,j)) →
awr_micro V2 CE(q,j) 直接拟合随机 j = 标签污染（非探索不足/散步信号弱）。
件B（重设计，硬前置）：
  ① 探索数据只用于估计每个 (state,j) 的 advantage；
  ② 训练目标 = 朝 advantage 高的 j 更新（advantage-weighted CE，
     权重按 A 排序/正值加权）；
  ③ 绝不把执行的随机 j 当 CE 硬监督标签。
  断言：随机 j 不再无条件进 CE（仅 positive-advantage 样本参与策略损失、
  权重 ∝ A）；随机 j 不当标签的代码断言随日志。
件C（重测门槛）：先跑 Gt 对照臂——须恢复 ≈40%（P56 −0.12 水平），
否则 AWR 目标未修好、不跑 Gn；Gt 恢复后再跑 Gn 主臂测 reward 净效应。
件D：A≡C、分叉六数冻结、饱和前置保留、题目载体不变、C1/C3 不启动。
禁止：Gt 与 Gn 平列；崩盘归因探索不足；IS/只正A/步幅限制当修正；
随机 j 当监督标签；跳过 Gt 直接报 Gn；写 C2 无效。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from p54b_repro import Net624, build_train, train_student
from p55c_awr import NetAWR, collect_selfplay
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
EPS = 0.25
N_EVAL = 1000
ANCHOR = {20261127: 40.1, 20281127: 38.2}


def collect_explore_p70(sdb, net, n_games=120, REWARD='Gt'):
    """探索采样收集。REWARD 选择终局 reward 类型（Gt 对照 / Gn 主）。
    仅采集，不训练；随机 j 只进数据、不做标签监督。"""
    bc = make_bc451(sdb)
    data = []
    rng_global = random.Random(7)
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
        zhu = g.zhu
        Gt = 1.0 if g.winner == 'zhu' else 0.0
        kills = 2 - len([q for q in g.alive_players()
                         if q.identity != 'zhu'])
        hand_diff = len(zhu.hand or []) - sum(
            len(q.hand or []) for q in g.alive_players()
            if q.identity != 'zhu')
        Gn = 1.0 * kills + 0.5 * hand_diff
        Gval = Gt if REWARD == 'Gt' else Gn
        for X, j in decs:
            data.append((X, j, Gval))
    return data


def awr_v2(net, data, steps=125, lr=1e-4):
    """重设计 AWR 目标（P70 件B）：
    值头 V 回归（smooth_l1(V,G)）→ A(s,j)=G−V.detach()；
    策略损失 = advantage-weighted CE：只对 A>0（positive advantage）样本、
    权重 ∝ A（归一化）。随机 j 仅作「该状态该动作」的索引、通过 A 加权
    决定是否/如何强化——绝不无条件 CE 拟合随机 j（v0 版即此断言）。"""
    nw = NetAWR(net)          # 深拷贝学生
    assert nw.enc is not net.enc
    opt = torch.optim.Adam(nw.parameters(), lr=lr)
    Xs = np.array([d[0] for d in data]).astype(np.float32)
    Js = np.array([d[1] for d in data], dtype=np.int64)
    Gs = np.array([d[2] for d in data], dtype=np.float32)
    n = len(data)
    rng = random.Random(2026)
    n_pos_total = 0
    for it in range(steps):
        idx = rng.sample(range(n), min(256, n))
        x = torch.from_numpy(Xs[idx])
        j = torch.from_numpy(Js[idx])
        G = torch.tensor(Gs[idx], dtype=torch.float32)
        V = nw(x, head='value')[:, 0]
        lv = F.smooth_l1_loss(V, G.detach())
        A = (G - V.detach())
        # 仅 positive advantage 样本加权更新（权重 ∝ A）
        pos = A > 0
        if pos.any():
            Ap = A[pos]
            w = Ap / (Ap.sum() + 1e-8)      # 权重 ∝ A 归一化
            q = nw(x[pos], head='policy')[:, 12:15]
            lp = F.cross_entropy(q, j[pos], reduction='none')
            lpol = (w.detach() * lp).sum()   # 朝 A 高方向强化
            n_pos_total += int(pos.sum())
        else:
            lpol = torch.tensor(0.0, requires_grad=True)
        loss = lv + lpol
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nw.parameters(), 10.0)
        opt.step()
    # 断言：随机 j 不当标签——策略损失仅来自 A>0 样本（正样本占比日志）
    frac = n_pos_total / max(1, steps * min(256, n))
    out = Net624()
    out.enc = copy.deepcopy(nw.enc)
    out.policy = copy.deepcopy(nw.policy)
    return out, frac


def eval_arm(sdb, net_a, n=N_EVAL):
    bc = make_bc451(sdb)
    wins = 0
    for gi in range(n):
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
                return False
            pick = cards[a]
            tgs = _lt(game, p, pick)
            name = pick.name
            if not (name in ('sha', 'juedou', 'guohe', 'shunshou')
                    and len(tgs) >= 1):
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
            else:
                Xf = encode624(game, p, cards, pick)
                x = torch.from_numpy(Xf).unsqueeze(0)
                with torch.no_grad():
                    qa = net_a(x)[0]
                j = int(torch.argmax(qa[12:15]).item())
                sel = []
                if j == 0 and len(tgs) >= 1:
                    sel.append(tgs[0])
                elif j == 1 and len(tgs) >= 2:
                    sel.append(tgs[1])
                elif j == 2:
                    sel.append(p)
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
    return 100.0 * wins / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'eps': EPS, 'N_eval': N_EVAL,
           'awr': 'advantage-weighted CE (仅A>0、权重∝A)',
           'gate': 'Gt 对照必须先恢复≈40%(P56−0.12) 才跑 Gn'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p70c2] config hash={cfg_hash} dry_run={args.dry_run}",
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
    # ---------- 重测门槛：先 Gt 对照臂 ----------
    dataGt = collect_explore_p70(SEED_SC, net_s, n_games=120, REWARD='Gt')
    net_gt, frac_gt = awr_v2(net_s, dataGt, steps=125, lr=1e-4)
    res_gt = {}
    for sdb in (20261127, 20281127):
        res_gt[sdb] = eval_arm(sdb, net_gt, N_EVAL)
    print(f"[件C Gt门槛] A'(Gt) s1={res_gt[20261127]:.1f}% "
          f"s2={res_gt[20281127]:.1f}% 锚=40.1/38.2 "
          f"正优势样本占比={100*frac_gt:.1f}%", flush=True)
    lines.append(f"[件C Gt门槛] s1={res_gt[20261127]:.1f}% "
                 f"s2={res_gt[20281127]:.1f}% 正优势={100*frac_gt:.1f}%")
    # 门槛：Gt 须恢复 ≈40（不低于锚−3pt）
    gate_ok = (res_gt[20261127] >= 40.1 - 3.0 and
               res_gt[20281127] >= 38.2 - 3.0)
    if not gate_ok:
        raise RuntimeError(
            f"[件C] Gt 门槛未过 (s1={res_gt[20261127]:.1f} s2="
            f"{res_gt[20281127]:.1f}) → AWR 目标未修好、不跑 Gn")
    lines.append("[件C] Gt 门槛过 ≈40(P56−0.12 水平) → 继续 Gn 主臂")
    print("[件C] Gt 门槛过 → 跑 Gn 主臂", flush=True)
    # ---------- Gn 主臂（Gt 恢复后） ----------
    dataGn = collect_explore_p70(SEED_SC, net_s, n_games=120, REWARD='Gn')
    net_gn, frac_gn = awr_v2(net_s, dataGn, steps=125, lr=1e-4)
    res_gn = {}
    for sdb in (20261127, 20281127):
        res_gn[sdb] = eval_arm(sdb, net_gn, N_EVAL)
    gain1 = res_gn[20261127] - ANCHOR[20261127]
    gain2 = res_gn[20281127] - ANCHOR[20281127]
    print(f"[件B Gn主臂] A'(Gn) s1={res_gn[20261127]:.1f}% "
          f"s2={res_gn[20281127]:.1f}% 锚差=+{gain1:+.1f}/+{gain2:+.1f}pt "
          f"正优势={100*frac_gn:.1f}%", flush=True)
    lines.append(f"[件B Gn主臂] s1={res_gn[20261127]:.1f}% "
                 f"s2={res_gn[20281127]:.1f}% 锚差=+{gain1:+.1f}/"
                 f"+{gain2:+.1f}pt 正优势={100*frac_gn:.1f}%")
    lines.append("[件D] A≡C/分叉六数冻结/饱和前置保留; 题目载体不变; "
                 "C1/C3 不启动")
    with open('data_rl/p70_c2.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()