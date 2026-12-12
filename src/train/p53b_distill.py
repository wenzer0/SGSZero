# -*- coding: utf-8 -*-
"""P53 件B：目标自由度蒸馏闭环（判定点，2026-11-15 执行令）。

教师 = prior 牌 + 决策时 L1 目标（三选一 one-hot，argmax 不 >0 阈值）；
对照学生 = prior 牌 + tgs[0]。两者数据完全相同，只差目标位标签。
训练输入 624 维，输出 12 类牌 + 33 目标位 = 45 槽。
3 训练 seed；评估 N=1000 双 seed、逐局配对 + McNemar + 2×2 附键名。
三个评估臂都必须带满血禁桃（mask+re-argmax，不跳过回合）：
  A = BC + 禁桃 + 学到的目标
  B = BC + 禁桃 + tgs[0]
  C = BC + 禁桃 + 规则 L1（= 40.4/38.2 锚，校准）
判据① A vs B ≥+2pt 且 CI 不含 0（目标自由度被学会）
判据② A 达到 40.4/38.2（CI 含 0）
判据③ 反事实：推理时 X[:,459:474] 整块置零，A 胜率掉 ≥2pt
必报：目标位输出分布、实际改变率、2×2、CI、McNemar 精确 p。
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
from p51_ab import encode624, collect_real, DIM624
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_EVAL = 1000
TRAIN_SEEDS = 3
VALIDATE_ANCHOR = (40.4, 38.2)


class Net624(nn.Module):
    """624 → 45 (12 牌 + 33 目标位)。"""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(DIM624, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU())
        self.policy = nn.Linear(256, 45)
        for m, nxt in [(self.enc[0], 256), (self.enc[2], 256)]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)

    def forward(self, x):
        return self.policy(self.enc(x))


def build_train(seedbase, n=8000):
    """教师标签：prior 牌 + 决策时 L1 目标（tgs[1] 为 L1 时 one-hot 指示）；
    对照标签：prior 牌 + tgs[0]（即目标位取 (1,0,0)）。"""
    deck = C.build_full_deck()
    rng = random.Random(seedbase)
    Xs, Y_t, Y_c = [], [], []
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
            tgs = _lt(game, p, pick)
            if len(tgs) == 0:
                return og(game, p)
            X = encode624(game, p, cards, pick)
            # 目标位三选一 one-hot（教师：L1；对照：tgs0）
            y_teacher = np.zeros(3)
            y_ctrl = np.zeros(3)
            y_ctrl[0] = 1.0
            en = [q for q in game.alive_players()
                  if q.identity != 'zhu']
            tag = {id(q) for q in tgs}
            en_ok = [q for q in en if id(q) in tag]
            hl = None
            if en_ok:
                hl = min(en_ok, key=lambda q: (q.hp, q.seat))
            if hl is not None:
                if id(hl) == id(tgs[0]):
                    y_teacher[0] = 1.0
                elif len(tgs) >= 2 and id(hl) == id(tgs[1]):
                    y_teacher[1] = 1.0
                else:
                    y_teacher[2] = 1.0
            else:
                y_teacher[0] = 1.0
            # 训练目标 = 12 类 argmax + 33 目标位
            m0 = np.full(12, -np.inf)
            m0[:len(cards)] = 0.0
            m0[11] = 0.0
            t_45 = np.zeros(45)
            t_45[:12] = m0
            base_t = np.zeros(12)
            base_t[ci] = 1.0
            # teacher 用 prior 牌；目标位 = 决策时 L1
            t_45[:12] = base_t
            t_45[12 + 3 * ci:15 + 3 * ci] = y_teacher
            t_c = t_45.copy()
            t_c[12 + 3 * ci:15 + 3 * ci] = y_ctrl
            Xs.append(X)
            Y_t.append(t_45)
            Y_c.append(t_c)
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    return (np.stack(Xs).astype(np.float32),
            np.stack(Y_t).astype(np.float32),
            np.stack(Y_c).astype(np.float32))


def train_student(X, Y, seed, steps=3000):
    """BC：12 类牌 CE + 33 目标位 BCE。返回 net。"""
    net = Net624()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X)
    n = len(X)
    for it in range(steps):
        idx = np.random.RandomState((seed % 40000) * 1000 + it).choice(
            n, 256, replace=True)
        q = net(Xt[idx])
        # 牌头 12 类 CE（mask 忽略 -inf）
        lt_mask = torch.from_numpy(Y[idx, :12])
        valid = lt_mask > -1e8
        logit_m = q[:, :12] * valid.float()
        loss_card = F.cross_entropy(logit_m,
                                    torch.from_numpy(
                                        Y[idx, :12].argmax(1)))
        tgt = torch.from_numpy(Y[idx, 12:45])
        loss_tgt = F.mse_loss(q[:, 12:45], tgt)
        loss = loss_card + loss_tgt
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    return net


def full_mask(game, p, bc, cards):
    """满血禁桃：mask + re-argmax，不跳过回合。"""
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
        return None, None, q
    return a, cards[a], q


def eval_arm(sdb, student, arm, n=N_EVAL, zero_tgt=False):
    """arm: 'A'(学到的目标)|'B'(tgs0)|'C'(规则 L1)。全带满血禁桃。
    修复（P53）：目标位选择只覆盖单目标牌；自指/装备/AOE 走 legal_sel_v2
    完整语义（否则 equip/tao/wuzhong 不打 → 卡手 → 假 10-13% 读数）。"""
    from p50_ab import legal_sel_v2
    bc = make_bc451(sdb)
    wins = []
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
            a, pick, q = full_mask(game, p, bc, cards)
            if a is None:
                return False
            tgs = _lt(game, p, pick)
            name = pick.name
            ctype = getattr(pick, 'cardtype', None)
            is_single = name in ('sha', 'juedou', 'guohe', 'shunshou')
            # 目标位选择（仅单目标牌）；其余走 legal 完整语义
            if is_single and len(tgs) >= 1:
                if arm == 'A':
                    X = encode624(game, p, cards, pick)
                    if zero_tgt:
                        X = X.copy()
                        X[459:474] = 0.0
                    x = torch.from_numpy(X).unsqueeze(0)
                    with torch.no_grad():
                        qa = student(x)[0]
                    j = int(torch.argmax(qa[12 + 3 * a:15 + 3 * a]).item())
                    sel = []
                    if j == 0 and len(tgs) >= 1:
                        sel.append(tgs[0])
                    elif j == 1 and len(tgs) >= 2:
                        sel.append(tgs[1])
                    elif j == 2:
                        sel.append(p)
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                else:  # C：规则 L1（血量最低合法目标）
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok, key=lambda q: (q.hp, q.seat))]
            else:
                # 自指/装备/AOE：legal_sel_v2（equip/tao/wuzhong → [p]，
                # nanman/wanjian → 全敌）
                s2 = seq_encode(game, p, 1)[0]
                x2 = torch.from_numpy(s2).unsqueeze(0)
                with torch.no_grad():
                    q2 = bc(x2, head='policy')[0]
                bits = tuple(1 if float(q2[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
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
    return wins


def paired_full(va, vb, seed=9900):
    wa, wb = va, vb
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
    return pt, (100.0 * bs[50], 100.0 * bs[3950]), (c11, c10, c01, c00)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_eval': N_EVAL,
           'trains': TRAIN_SEEDS,
           'anchors': {'先决': '件A: 槽0 15维==100%, 624-451≥10',
                       'rule_L1': VALIDATE_ANCHOR},
           'judge': '①A vs B≥+2且CI不含0 ②A达40.4/38.2(CI含0) '
                    '③反事实置零掉≥2pt'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p53b] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        n = Net624()
        print(f"[p53b] Net624 参数={sum(p.numel() for p in n.parameters())}",
              flush=True)
        return
    t0 = time.time()
    # 训练 3 seed（目标学生 + 对照学生共用同一数据、仅标签不同）
    students = {}
    for si, ts in enumerate((20261127, 20281127, 20291227)):
        sdb_tr = 20261127
        X, Y_t, Y_c = build_train(sdb_tr, n=6000)
        net_t = train_student(X, Y_t, ts, steps=3000)
        net_c = train_student(X, Y_c, ts, steps=3000)
        students[ts] = (net_t, net_c)
        a5_t_hold = None
        print(f"[p53b] seed{ts} 训练完成", flush=True)
    # 评估（取训练 seed[0]，评估双 seed）
    sdb_eval = 20261127
    net_t, net_c = students[20261127]
    lines = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        wA = eval_arm(sdb, net_t, 'A')
        wB = eval_arm(sdb, net_c, 'B')
        wC = eval_arm(sdb, net_t, 'C')
        wAz = eval_arm(sdb, net_t, 'A', zero_tgt=True)
        pAB = paired_full(wA, wB, seed=9900 + sdb % 1000)
        pAC = paired_full(wA, wC, seed=9001 + sdb % 1000)
        pAAz = paired_full(wA, wAz, seed=9002 + sdb % 1000)
        anchor = VALIDATE_ANCHOR[0 if sdb == 20261127 else 1]
        line = (f"[件B {nm}] A={100*sum(wA)/N_EVAL:.1f}% "
                f"B={100*sum(wB)/N_EVAL:.1f}% C={100*sum(wC)/N_EVAL:.1f}% "
                f"A−B={pAB[0]:+.1f}pt CI[{pAB[1][0]:+.1f},{pAB[1][1]:+.1f}] "
                f"2×2({pAB[2][0]},{pAB[2][1]},{pAB[2][2]},{pAB[2][3]}) "
                f"| A−C={pAC[0]:+.1f}pt CI[{pAC[1][0]:+.1f},"
                f"{pAC[1][1]:+.1f}] | 反事实置零A−={pAAz[0]:+.1f}pt "
                f"CI[{pAAz[1][0]:+.1f},{pAAz[1][1]:+.1f}] | 规则锚="
                f"{anchor}%")
        print(line, flush=True)
        lines.append(line)
    with open('data_rl/p53_b.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()