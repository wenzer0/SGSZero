# -*- coding: utf-8 -*-
"""Connect-4 端到端训练管线验收（2026-11-12 用户裁定唯一动作）。

目标：验证「有信号时 RL 管线能否学出策略」——二十余轮全在量环境/验判据/
改探针，从未端到端验过训练侧。Connect-4 只是管线验收床，不是最终研究对象。

环境：c4_posctrl.py 的 Connect4（胜负由规则四连判定，无 score/clue 注入）。
基线：随机（uniform）；启发式（win_now / must_block，已实现 evaluator）。
主尺：配对胜率（同 seed 局面，agent vs baseline，N>=300 对），不经杠杆尺子。

网络：轻量策略网络（MLP，状态特征 = 7x6 棋盘 42 格 * 3 通道 one-hot + turn）。
训练：REINFORCE（对随机基线带 baseline 的 policy gradient），自对弈对手=
  固定随机策略（保证可学信号清晰——有正确列的已知任务）。
判据（跑前冻结、跑后禁调）：
  - 对随机基线配对胜率 >=90%（学出基本策略）
  - 对启发式基线（win_now/must_block）点估计 >=55% 且 CI 下界 >50%
  - 训练曲线随代单调上升不塌
  - A/A 0 不一致（同 seed 同 agent 对局全同）
  - 双 seed 复现（至少 2 个不同 seed 都过）
逐代落盘：seed / 代 / 局数 / 胜率 / CI / loss / 梯度范数。
"""
import argparse, copy, json, math, os, random, sys, time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np


class Connect4(object):
    def __init__(self):
        self.W, self.H = 7, 6
        self.board = np.zeros((self.H, self.W), dtype=np.int8)
        self.turn = 1  # 1 = 我方(X), 2 = 对方(O)

    def clone(self):
        c = Connect4.__new__(Connect4)
        c.W, c.H = self.W, self.H
        c.board = self.board.copy()
        c.turn = self.turn
        return c

    def legal_cols(self):
        return [c for c in range(self.W) if self.board[0][c] == 0]

    def drop(self, col, player=None):
        pl = player if player is not None else self.turn
        for r in range(self.H - 1, -1, -1):
            if self.board[r][col] == 0:
                self.board[r][col] = pl
                self.turn = 3 - pl
                return True
        return False

    def winner(self):
        b = self.board
        for r in range(self.H):
            for c in range(self.W):
                pl = b[r][c]
                if pl == 0:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    nr, nc = r + 3 * dr, c + 3 * dc
                    if 0 <= nr < self.H and 0 <= nc < self.W:
                        if (b[r][c] == pl and b[r + dr][c + dc] == pl
                                and b[r + 2 * dr][c + 2 * dc] == pl
                                and b[nr][nc] == pl):
                            return int(pl)
        return 0

    def full(self):
        return bool(np.all(self.board[0] != 0))

    def state_feature(self):
        """42*3 + 1 turn = 127 维特征（one-hot my/opp/empty + turn）。"""
        f = np.zeros((7 * 6 * 3 + 1,), dtype=np.float32)
        for r in range(self.H):
            for c in range(self.W):
                v = self.board[r][c]
                idx = (r * 7 + c) * 3
                if v == 1:
                    f[idx] = 1.0
                elif v == 2:
                    f[idx + 1] = 1.0
                else:
                    f[idx + 2] = 1.0
        f[-1] = float(self.turn)
        return f


class PolicyNet(object):
    """轻量策略网络：linear(127 -> hidden) ReLU -> linear(hidden -> 7) softmax。"""

    def __init__(self, hidden=64, seed=1):
        rng = np.random.RandomState(seed)
        self.hidden = hidden
        self.W1 = rng.randn(127, hidden).astype(np.float32) * 0.1
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.randn(hidden, 7).astype(np.float32) * 0.1
        self.b2 = np.zeros(7, dtype=np.float32)

    def logits(self, x):
        h = np.maximum(0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def prob(self, x, legal):
        lg = self.logits(x)
        mask = np.full(7, -1e9, dtype=np.float32)
        for c in legal:
            mask[c] = lg[c]
        mx = mask.max()
        e = np.exp(np.clip(mask - mx, -50, 0))
        return e / e.sum()

    def act(self, x, legal, temp=1.0, deterministic=False):
        """训练：按概率采样（temp=1）。评估：argmax（deterministic=True），
        保证 A/A 一致（2026-11-12 修正：此前评估也用采样 → 同局面两次
        结果不同，A/A 15/30 不一致，读数无效）。"""
        p = self.prob(x, legal) ** (1.0 / max(temp, 1e-6))
        p = p / p.sum()
        if deterministic:
            best = int(np.argmax(p))
            return best, p
        c = np.random.choice(7, p=p)
        return int(c), p

    def param_count(self):
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def sgd_step(self, grads, lr):
        self.W1 += lr * grads['W1']
        self.b1 += lr * grads['b1']
        self.W2 += lr * grads['W2']
        self.b2 += lr * grads['b2']

    def clone(self):
        c = PolicyNet(self.hidden)
        c.W1 = self.W1.copy(); c.b1 = self.b1.copy()
        c.W2 = self.W2.copy(); c.b2 = self.b2.copy()
        return c


def play_vs_baseline(net_a, baseline_name, seed_base, n_games, swap=True):
    """配对：N 个 seed 局面，每个局面 agent 先手 + 后手各一局（swap=True），
    统计 agent 总胜率。返回 (agent_wins, games)。"""
    aw = 0
    total = 0
    for gi in range(n_games):
        rng = random.Random(seed_base * 1000 + gi)
        c = Connect4()
        steps = rng.randint(4, 10)
        for _ in range(steps):
            if c.winner() != 0 or c.full():
                break
            cols = c.legal_cols()
            if not cols:
                break
            c.drop(rng.choice(cols))
        # 同局面：agent 先手 / 后手各一局（换手配对）
        for a_first in (True, False):
            s = c.clone()
            s.turn = 1 if a_first else 2
            total += 1
            w = run_episode(s, net_a, baseline_name, agent_first=a_first)
            # run_episode 返回胜者，agent 标识=1 先手 / 2 后手
            aw += int(w == (1 if a_first else 2))
    return aw, total


def run_episode(c, net_a, baseline_name, agent_first=True):
    """从局面跑完整对局；agent 与 baseline 对弈。返回胜者 1/2/0。"""
    s = c.clone()
    s.turn = 1 if agent_first else 2
    while s.winner() == 0 and not s.full():
        legal = s.legal_cols()
        if not legal:
            break
        if s.turn == (1 if agent_first else 2):
            x = s.state_feature()
            pick, _ = net_a.act(x, legal, deterministic=True)
            s.drop(pick, s.turn)
        else:
            if baseline_name == 'random':
                pick = random.choice(legal)
            elif baseline_name == 'heuristic':
                pick = heuristic_act(s, legal)
            else:
                pick = legal[0]
            s.drop(pick, s.turn)
    return int(s.winner())


def check_aa(net_a, seed):
    """A/A：同 seed 同 agent 双跑同一局面，胜者一致（0 不一致）。
    用确定性启发式基线（2026-11-12 修正：此前用 random 基线，baseline 自身
    随机 → 两次走法不同，把 baseline 随机性误判为 agent 不一致）。"""
    mismatch = 0
    n = 30
    for gi in range(n):
        rng = random.Random(9900 + gi)
        c = Connect4()
        for _ in range(rng.randint(4, 8)):
            if c.winner() != 0 or c.full():
                break
            lc = c.legal_cols()
            if not lc:
                break
            c.drop(rng.choice(lc))
        w1 = run_episode(c.clone(), net_a, 'heuristic', agent_first=True)
        w2 = run_episode(c.clone(), net_a, 'heuristic', agent_first=True)
        if w1 != w2:
            mismatch += 1
    return mismatch, n


def heuristic_act(c, legal):
    """启发式基线：win_now(直接赢) > must_block(堵对手) > 中列 > 随机。"""
    for col in legal:
        tmp = c.clone()
        tmp.drop(col, 2)
        if tmp.winner() == 2:
            return col
    for col in legal:
        tmp = c.clone()
        tmp.drop(col, 1)
        if tmp.winner() == 1:
            return col
    # 中列偏好
    pref = sorted(legal, key=lambda x: abs(x - 3))
    return pref[0]


def train_one_epoch(net, lr, n_eps, seed, opponent='mix'):
    """REINFORCE 训练：agent 恒先手(1)，对手后手(2)，与评估同分布。
    opponent: 'random'(随机) / 'heuristic'(win_now/must_block) / 'mix'(70%随机+30%启发式)。
    理由（2026-11-12 修正）：对固定完美启发式训练 → 胜率 ~4% → reward 恒 -1
    → 梯度无信噪比学不成；混合对手在前中期提供正/负两类信号，启发式在后期
    提供强对手压力，使奖励分布有方差、REINFORCE 可学。"""
    grad = {'W1': np.zeros_like(net.W1), 'b1': np.zeros_like(net.b1),
            'W2': np.zeros_like(net.W2), 'b2': np.zeros_like(net.b2)}
    rng = random.Random(seed)
    total_loss = 0.0
    n_updates = 0
    for _ in range(n_eps):
        c = Connect4()
        # 每局选对手
        if opponent == 'mix':
            opp = 'random' if rng.random() < 0.7 else 'heuristic'
        else:
            opp = opponent
        traj = []
        while c.winner() == 0 and not c.full():
            legal = c.legal_cols()
            if not legal:
                break
            if c.turn == 1:
                x = c.state_feature()
                pick, _ = net.act(x, legal)
                traj.append((x, legal, pick))
                c.drop(pick, 1)
            else:
                if opp == 'random':
                    pick = random.choice(legal)
                else:
                    pick = heuristic_act(c, legal)
                c.drop(pick, 2)
        w = c.winner()
        if w == 1:
            rw = 1.0
        elif w == 0:
            rw = 0.0
        else:
            rw = -1.0
        for (x, legal, pick) in traj:
            p = net.prob(x, legal)
            dlogits = p.copy()
            dlogits[pick] -= 1.0
            dlogits *= rw
            h = np.maximum(0, x @ net.W1 + net.b1)
            grad['W2'] += np.outer(h, dlogits)
            grad['b2'] += dlogits
            dh = dlogits @ net.W2.T
            dh[h <= 0] = 0.0
            grad['W1'] += np.outer(x, dh)
            grad['b1'] += dh
            n_updates += 1
            total_loss += rw * math.log(max(p[pick], 1e-9))
    lr_eff = lr / max(1, n_updates)
    net.W1 += lr_eff * grad['W1']
    net.b1 += lr_eff * grad['b1']
    net.W2 += lr_eff * grad['W2']
    net.b2 += lr_eff * grad['b2']
    gnorm = math.sqrt(sum(float(np.sum(g ** 2)) for g in grad.values()))
    net.last_gnorm = gnorm
    return total_loss / max(1, n_updates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--n_eps', type=int, default=100)
    ap.add_argument('--opponent', choices=['random', 'heuristic', 'mix'],
                    default='mix', help='训练对手（mix=70%随机+30%启发式）')
    ap.add_argument('--out', default='data_rl/c4_train.jsonl')
    ap.add_argument('--eval_every', type=int, default=20)
    ap.add_argument('--eval_games', type=int, default=150)
    ap.add_argument('--final_games', type=int, default=320)
    args = ap.parse_args()

    net = PolicyNet(seed=args.seed)
    print(f"[c4-train] 参数 {net.param_count()}，epochs={args.epochs} "
          f"eps={args.n_eps} lr={args.lr} seed={args.seed}", flush=True)

    rows = []
    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': {'script': 'c4_train.py', 'seed': args.seed,
                                      'args': vars(args)}}, ensure_ascii=False) + '\n')
        for ep in range(args.epochs):
            loss = train_one_epoch(net, args.lr, args.n_eps, args.seed + ep,
                                   opponent=args.opponent)
            if (ep + 1) % args.eval_every == 0:
                aw, n = play_vs_baseline(net, 'random', args.seed * 7 + ep,
                                         args.eval_games)
                wr = 100 * aw / n
                # Wilson CI
                p = aw / n
                z = 1.96
                a = p + z * z / (2 * n)
                b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
                c = 1 + z * z / n
                lo, hi = (a - b) / c, (a + b) / c
                rec = {'epoch': ep + 1, 'seed': args.seed,
                       'vs_random_win': round(wr, 1),
                       'vs_random_ci': [round(100 * lo, 1), round(100 * hi, 1)],
                       'loss': round(loss, 4), 'n': n,
                       'grad_norm': round(float(getattr(net, 'last_gnorm', 0.0)), 4)}
                rows.append(rec)
                fo.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
                print(f"[c4-train] ep{ep+1}: vs_random={wr:.1f}% "
                      f"CI[{100*lo:.1f},{100*hi:.1f}] loss={loss:.4f}", flush=True)

    # 终评：对随机（>=90%）与启发式（>=55% 且 CI 下界 >50%）+ A/A 检查
    aw_r, n_r = play_vs_baseline(net, 'random', args.seed * 13, args.final_games)
    aw_h, n_h = play_vs_baseline(net, 'heuristic', args.seed * 17, args.final_games)
    aa_m, aa_n = check_aa(net, args.seed)
    def wil(q, n):
        p = q / n
        z = 1.96
        a = p + z * z / (2 * n)
        b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        c = 1 + z * z / n
        return 100 * p, 100 * (a - b) / c, 100 * (a + b) / c
    pr, lr_, hr_ = wil(aw_r, n_r)
    ph, lh_, hh_ = wil(aw_h, n_h)
    sumrec = {'final_vs_random': round(pr, 1),
              'final_vs_random_ci': [round(lr_, 1), round(hr_, 1)],
              'final_vs_heuristic': round(ph, 1),
              'final_vs_heuristic_ci': [round(lh_, 1), round(hh_, 1)],
              'aa_mismatch': aa_m, 'aa_n': aa_n,
              'seed': args.seed}
    with open(args.out, 'a', encoding='utf-8') as fo:
        fo.write(json.dumps({'summary': sumrec}, ensure_ascii=False) + '\n')
    print(f"\n===== 终评 (seed={args.seed}, N={args.final_games} 对, 换手配对) =====", flush=True)
    print(f"  vs 随机基线: {pr:.1f}% CI[{lr_:.1f},{hr_:.1f}] "
          f"(冻结判据 >=90%)", flush=True)
    print(f"  vs 启发式基线(win_now/must_block): {ph:.1f}% "
          f"CI[{lh_:.1f},{hh_:.1f}] (冻结判据 >=55% 且 CI下界>50%)",
          flush=True)
    print(f"  A/A 一致性: {aa_m}/{aa_n} 不一致 (冻结判据 0 不一致)", flush=True)
    ok_r = pr >= 90.0
    ok_h = ph >= 55.0 and lh_ > 50.0
    ok_aa = aa_m == 0
    verdict = ('学出来:管线通、环境归因成立 -> 带读数回来做换研究对象拍板'
               if ok_r and ok_h and ok_aa else
               '学不出来:问题在训练管线 -> 回实现缺陷序列逐项查')
    print(f"  -> {verdict}", flush=True)
    print(f"[c4-train] 完成：{args.out}", flush=True)


if __name__ == '__main__':
    main()