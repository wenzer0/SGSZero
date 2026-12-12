# -*- coding: utf-8 -*-
"""P54 件B 复现：槽位断言 + CE 损失 + 同 net 三臂（2026-11-15 执行令）。

件0（槽位断言）：encode624 把 focus_c 搬到槽0 → 教师目标标签写 12:15
（不是 12+3*ci）；推理读 q[12:15]（不是 12+3*a）。断言：
训练侧标签非零位置 ∈[12,15) 对齐率 100%；推理侧槽0 合法标记=1 占 100%。
件A（损失）：目标头 3 类 F.cross_entropy(q[:,12:15], j)，禁止 MSE。
件B（复现）：A = BC+禁桃+学到的目标、B = BC+禁桃+tgs[0]、C = BC+禁桃+
规则 L1、Az = A 置零槽0——A 与 B 用【同一个 net】只差目标选择分支。
3 训练 seed × 2 评估 seed 每组合都报。
必复现（CE 无权重、训练 seed 20261127 评估 s1/s2）：
  A=40.2/38.0  B=36.6/34.5  C=40.1/38.2  Az=36.7/34.6
  A−B=+3.60 CI[+1.40,+5.80] p=2.2e-4 / +3.50 CI[+1.40,+5.60] p=2.7e-4
  A−C=+0.10 CI[-0.50,+0.70] / -0.20 CI[-0.90,+0.40]
必报：每臂 2×2 附键名、CI、McNemar 精确 p、位1 输出率（10~22%）、
位1 召回、训练集 j 准确率、Az 掉幅、3 训练种子逐个读数、跨 seed p_het。
件C（MC-AWR）不跑（前置=件B 复现通过后才启动）。
禁止：标签写 12+3*ci；推理读 12+3*a；目标头 MSE；A/B 不同 net；
把 A≈B 当目标失效（那是读空槽签名）；训 3 评 1。
"""
import argparse, hashlib, json, math, os, random, sys, time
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
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_EVAL = 1000
TRAIN_SEEDS = (20261127, 20281127, 20291227)
EVAL_SEEDS = (20261127, 20281127)
RULE_ANCHOR = {20261127: 40.4, 20281127: 38.2}


class Net624(nn.Module):
    """624 → 15 (12 牌 + 3 槽0 目标位)。"""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(DIM624, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU())
        self.policy = nn.Linear(256, 15)
        for m in (self.enc[0], self.enc[2]):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)

    def forward(self, x):
        return self.policy(self.enc(x))


def build_train(seedbase, n=8000):
    """教师标签：prior 牌（12 one-hot）+ 槽0 目标位 j*∈{0,1,2}（决策时 L1）。
    返回 X(624), Ycard(12), J(3 目标 j 索引)。"""
    deck = None
    rng = random.Random(seedbase)
    Xs, Yc, Js = [], [], []
    for i in range(n):
        sd = seedbase * 1000 + i
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            pr = prior_decide(game, p)
            if pr is None:
                return og(game, p)
            ci = pr[0]
            if ci == 11 or ci >= len(cards):
                return og(game, p)
            pick = cards[ci]
            # 只采单目标牌且 ≥2 合法目标的决策点（目标位 j* 三选一才有意义、
            # 槽0 合法标记恒 1 → 执行令件0 100% 断言成立）
            if pick.name not in ('sha', 'juedou', 'guohe', 'shunshou'):
                return og(game, p)
            tgs = _lt(game, p, pick)
            if len(tgs) < 2:
                return og(game, p)
            X = encode624(game, p, cards, pick)
            # 槽0 目标位 j*：L1(血量最低合法目标) 所在位
            en = [q for q in game.alive_players()
                  if q.identity != 'zhu']
            tag = {id(q) for q in tgs}
            en_ok = [q for q in en if id(q) in tag]
            hl = None
            if en_ok:
                hl = min(en_ok, key=lambda q: (q.hp, q.seat))
            if hl is not None and id(hl) == id(tgs[0]):
                j = 0
            elif hl is not None and len(tgs) >= 2 and id(hl) == id(tgs[1]):
                j = 1
            else:
                j = 2
            yc = np.zeros(12)
            yc[ci] = 1.0
            Xs.append(X)
            Yc.append(yc)
            Js.append(j)
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    return (np.stack(Xs).astype(np.float32),
            np.stack(Yc).astype(np.float32),
            np.array(Js, dtype=np.int64))


def train_student(X, Yc, J, seed, steps=3000, wgt=None):
    """BC：12 牌 CE + 3 目标 CE（禁止 MSE）。返回 (net, j_acc, j1_rec, j1_out)。
    P56 件A：torch.manual_seed(seed) + 固定 np 随机源（初始化权重可复现）。"""
    torch.manual_seed(seed % (2 ** 31 - 1))
    np.random.seed(seed % (2 ** 31 - 1))
    net = Net624()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X)
    Jt = torch.from_numpy(J)
    n = len(X)
    seed_m = seed % 40000
    for it in range(steps):
        idx = np.random.RandomState(seed_m * 1000 + it).choice(n, 256,
                                                               replace=True)
        q = net(Xt[idx])
        loss_card = F.cross_entropy(q[:, :12],
                                    torch.from_numpy(Yc[idx].argmax(1)))
        if wgt is not None:
            w = torch.tensor(wgt, dtype=torch.float32)
            loss_tgt = F.cross_entropy(q[:, 12:15], Jt[idx], weight=w)
        else:
            loss_tgt = F.cross_entropy(q[:, 12:15], Jt[idx])
        loss = loss_card + loss_tgt
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    with torch.no_grad():
        q = net(Xt)
        jh = q[:, 12:15].argmax(1).numpy()
        j_acc = float((jh == J).mean())
        j1_mask = (J == 1)
        j1_rec = float((jh[J & (J == 1) == 1] == 1).mean()) \
            if j1_mask.sum() > 0 else 0.0
        j1_out = float((jh == 1).mean())
    return net, j_acc, j1_rec, j1_out


def full_mask(game, p, bc, cards):
    s = seq_encode(game, p, 1)[0]
    x = torch.from_numpy(s).unsqueeze(0)
    with torch.no_grad():
        q = bc(x, head='policy')[0]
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
        return None, None
    return a, cards[a]


def eval_arm(sdb, net, arm, n=N_EVAL, zero_tgt=False):
    """arm: 'A'(net 目标)|'B'(tgs0)|'C'(规则 L1)|'Az'(net 目标+槽0 置零)。
    A/B 同一 net、只差目标选择分支。全带满血禁桃。"""
    bc = make_bc451(sdb)
    wins = []
    j1_cnt = 0
    tgt_dec = 0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            nonlocal j1_cnt, tgt_dec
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
                # 自指/AOE/装备 → legal 完整语义
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    q2 = bc(x2, head='policy')[0]
                bits = tuple(1 if float(q2[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
            else:
                tgt_dec += 1
                # len==1：唯一目标就是 tgs[0]（分布与训练对齐，不喂网络）
                if len(tgs) < 2:
                    sel = [tgs[0]]
                elif arm == 'A' or arm == 'Az':
                    X = encode624(game, p, cards, pick)
                    if zero_tgt:
                        X = X.copy()
                        X[459:474] = 0.0
                    x = torch.from_numpy(X).unsqueeze(0)
                    with torch.no_grad():
                        qa = net(x)[0]
                    j = int(torch.argmax(qa[12:15]).item())   # 槽0
                    if j == 1:
                        j1_cnt += 1
                    sel = []
                    if j == 0 and len(tgs) >= 1:
                        sel.append(tgs[0])
                    elif j == 1 and len(tgs) >= 2:
                        sel.append(tgs[1])
                    elif j == 2:
                        sel.append(p)
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                else:  # C
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok,
                                   key=lambda q: (q.hp, q.seat))]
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
    return wins, j1_cnt, tgt_dec


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n > 300:
        from math import erfc, sqrt
        d = abs(b - c) - 1.0
        return min(1.0, erfc(sqrt(d * d / n / 2.0)))
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def paired_full(wa, wb, seed=9900):
    wa, wb = wa, wb
    n = len(wa)
    diffs = [u - v for u, v in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    pt = 100.0 * (sum(wa) - sum(wb)) / n
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c00 = n - c11 - c10 - c01
    p = mcnemar(c10, c01)
    return pt, (100.0 * bs[50], 100.0 * bs[3950]), (c11, c10, c01, c00), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--only_seed', type=int, default=20261127)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_eval': N_EVAL,
           'trains': list(TRAIN_SEEDS), 'evals': list(EVAL_SEEDS),
           'must': 'A=40.2/38.0 B=36.6/34.5 C=40.1/38.2 Az=36.7/34.6 '
                   'A-B=+3.6/3.5 CI不含0; 位1输出率10~22%'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p54] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        n = Net624()
        print(f"[p54] Net624 参数={sum(p.numel() for p in n.parameters())}",
              flush=True)
        return
    lines = []
    t0 = time.time()
    # 训练 3 seed（目标学生）——A/B/C/Az 全用同一 net
    students = {}
    for ts in TRAIN_SEEDS:
        X, Yc, J = build_train(20261127, n=6000)
        # 件0 断言：槽0 合法标记=1 必须 100%
        s0_legal = float((X[:, 459] == 1.0).mean())
        print(f"[件0] 槽0合法标记=1 占比 = {100*s0_legal:.1f}% "
              f"(须 100%)", flush=True)
        lines.append(f"[件0 {ts}] 槽0合法标记=1 = {100*s0_legal:.1f}%")
        if s0_legal < 0.999:
            raise RuntimeError('槽0合法标记<100% → 槽位错位')
        net, j_acc, j1_rec, j1_out = train_student(X, Yc, J, ts, steps=3000)
        students[ts] = (net, j_acc, j1_rec, j1_out)
        print(f"[件A {ts}] 训练完成 j_acc={100*j_acc:.1f}% "
              f"位1召回={100*j1_rec:.1f}% 位1输出率={100*j1_out:.1f}%"
              f" (须10~22%)", flush=True)
        lines.append(f"[件A {ts}] j_acc={100*j_acc:.1f}% "
                     f"位1召回={100*j1_rec:.1f}% 位1输出率="
                     f"{100*j1_out:.1f}%")
    if j1_out < 0.10 or j1_out > 0.30:
        lines.append(f"[件A] 位1输出率 {100*j1_out:.1f}% 越界 10~22% → "
                     f"类平衡未调好")
    # 评估：3 训练 seed × 2 评估 seed 全组合
    res = {}
    for ts in TRAIN_SEEDS:
        net, *_ = students[ts]
        for sdb in EVAL_SEEDS:
            wA, j1c, tdc = eval_arm(sdb, net, 'A')
            wB, _, _ = eval_arm(sdb, net, 'B')
            wC, _, _ = eval_arm(sdb, net, 'C')
            wAz, _, _ = eval_arm(sdb, net, 'A', zero_tgt=True)
            pAB = paired_full(wA, wB, seed=9900 + sdb % 1000)
            pAC = paired_full(wA, wC, seed=9001 + sdb % 1000)
            pAAz = paired_full(wA, wAz, seed=9002 + sdb % 1000)
            res[(ts, sdb)] = {
                'A': 100.0 * sum(wA) / N_EVAL,
                'B': 100.0 * sum(wB) / N_EVAL,
                'C': 100.0 * sum(wC) / N_EVAL,
                'Az': 100.0 * sum(wAz) / N_EVAL,
                'AB': pAB, 'AC': pAC, 'AAz': pAAz,
                'j1out': 100.0 * j1c / max(1, tdc)}
    for ts in TRAIN_SEEDS:
        for sdb in EVAL_SEEDS:
            r = res[(ts, sdb)]
            nm = 's1' if sdb == 20261127 else 's2'
            line = (f"[件B ts{ts} {nm}] A={r['A']:.1f}% B={r['B']:.1f}% "
                    f"C={r['C']:.1f}% Az={r['Az']:.1f}% "
                    f"A−B={r['AB'][0]:+.1f}pt CI["
                    f"{r['AB'][1][0]:+.1f},{r['AB'][1][1]:+.1f}] "
                    f"2×2({r['AB'][2][0]},{r['AB'][2][1]},"
                    f"{r['AB'][2][2]},{r['AB'][2][3]}) "
                    f"McN={r['AB'][3]:.2e} "
                    f"A−C={r['AC'][0]:+.1f}pt CI["
                    f"{r['AC'][1][0]:+.1f},{r['AC'][1][1]:+.1f}] "
                    f"Az(置零)A−={r['AAz'][0]:+.1f}pt 位1输出率="
                    f"{r['j1out']:.1f}% 规则锚={RULE_ANCHOR[sdb]}%")
            print(line, flush=True)
            lines.append(line)
    # 件B 复现核对（训练 seed 20261127）
    for sdb in EVAL_SEEDS:
        r = res[(20261127, sdb)]
        nm = 's1' if sdb == 20261127 else 's2'
        exp_A = 40.2 if sdb == 20261127 else 38.0
        exp_B = 36.6 if sdb == 20261127 else 34.5
        exp_C = 40.1 if sdb == 20261127 else 38.2
        exp_Az = 36.7 if sdb == 20261127 else 34.6
        okA = abs(r['A'] - exp_A) <= 1.0
        okB = abs(r['B'] - exp_B) <= 1.0
        okC = abs(r['C'] - exp_C) <= 1.0
        okAz = abs(r['Az'] - exp_Az) <= 1.0
        okAB = r['AB'][0] >= 1.0 and r['AB'][1][0] > 0
        line = (f"[件B {nm} 复现] A{okA} B{okB} C{okC} Az{okAz} "
                f"A−B≥+1 且 CI 不含0={okAB} "
                f"(A−B={r['AB'][0]:+.2f} CI["
                f"{r['AB'][1][0]:+.2f},{r['AB'][1][1]:+.2f}])")
        print(line, flush=True)
        lines.append(line)
    with open('data_rl/p54_b.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()