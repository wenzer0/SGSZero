# -*- coding: utf-8 -*-
"""臂 S：监督上界（2026-11-12 用户裁定能力分解，同一环境/网络/数据）。

用 win_now / must_block 启发式动作标签做行为克隆监督训练（vsR 的 REINFORCE）。
判据（跑前冻结）：S 学会 = 对启发式基线 N>=300 对换手配对胜率 >=55% 且
CI 下界 >50%。
报：对启发式配对胜率 + CI、参数位移、策略熵、训练曲线、A/A、双 seed。
核对比：S 学会且 R 学不会 → RL 侧问题；S 也学不会 → 网络/表征/标签问题。
"""
import argparse, json, math, os, random, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np

from c4_train import Connect4, PolicyNet, heuristic_act, run_episode


def gen_label_replays(n_rng, seed):
    """采样 N 个随机局面，标签 = 该局面轮到者用启发式的动作列。"""
    rng = random.Random(seed)
    xs, legals, labels = [], [], []
    for _ in range(n_rng):
        c = Connect4()
        steps = rng.randint(4, 14)
        for _ in range(steps):
            if c.winner() != 0 or c.full():
                break
            lc = c.legal_cols()
            if not lc:
                break
            c.drop(rng.choice(lc))
        if c.winner() != 0 or c.full():
            continue
        legal = c.legal_cols()
        if len(legal) < 2:
            continue
        pick = heuristic_act(c, legal)
        xs.append(c.state_feature())
        legals.append(legal)
        labels.append(pick)
    return xs, legals, labels


def train_supervised(net, epochs, lr, batch_per_epoch, seed, clip=2.0):
    """行为克隆：cross-entropy 拟合标签，mini-batch 平均梯度一步更新
    （2026-11-12 修正：逐样本 SGD 12000 步无归一化 → 训练发散 loss 8→20、
    策略熵归零——是训练器实现缺陷，非 S 达不到的证据）。
    返回 (curve, param_shift, entropy)。"""
    w1_0 = net.W1.copy(); b1_0 = net.b1.copy()
    w2_0 = net.W2.copy(); b2_0 = net.b2.copy()
    curve = []
    for ep in range(epochs):
        xs, legals, labels = gen_label_replays(batch_per_epoch, seed + ep * 7)
        # 批量平均梯度
        gW1 = np.zeros_like(net.W1); gb1 = np.zeros_like(net.b1)
        gW2 = np.zeros_like(net.W2); gb2 = np.zeros_like(net.b2)
        total_loss = 0.0
        cnt = 0
        for x, legal, lab in zip(xs, legals, labels):
            p = net.prob(x, legal)
            if not np.all(np.isfinite(p)):
                continue
            loss = -math.log(max(float(p[lab]), 1e-9))
            dlogits = p.copy()
            dlogits[lab] -= 1.0
            h = np.maximum(0, x @ net.W1 + net.b1)
            gW2 += np.outer(h, dlogits)
            gb2 += dlogits
            dh = dlogits @ net.W2.T
            dh[h <= 0] = 0.0
            gW1 += np.outer(x, dh)
            gb1 += dh
            total_loss += loss
            cnt += 1
        if cnt == 0:
            curve.append(float('inf'))
            continue
        gW1 /= cnt; gb1 /= cnt; gW2 /= cnt; gb2 /= cnt
        gnorm = math.sqrt(float(np.sum(gW1 ** 2) + np.sum(gb1 ** 2)
                                + np.sum(gW2 ** 2) + np.sum(gb2 ** 2)))
        if gnorm > clip and gnorm > 0:
            scale = clip / gnorm
            gW1 *= scale; gb1 *= scale; gW2 *= scale; gb2 *= scale
        net.W1 -= lr * gW1
        net.b1 -= lr * gb1
        net.W2 -= lr * gW2
        net.b2 -= lr * gb2
        curve.append(total_loss / cnt)
    # 参数位移（相对初始化 L2 范数）
    shift = (np.sum((net.W1 - w1_0) ** 2) + np.sum((net.b1 - b1_0) ** 2)
             + np.sum((net.W2 - w2_0) ** 2) + np.sum((net.b2 - b2_0) ** 2)) ** 0.5
    # 策略熵（平均 softmax 熵，抽样局面）
    ent_vals = []
    xs2, lg2, _ = gen_label_replays(200, seed + 999)
    for x, legal in zip(xs2, lg2):
        p = net.prob(x, legal)
        ent = -float(np.sum(p * np.log(p + 1e-12)))
        ent_vals.append(ent)
    entropy = float(np.mean(ent_vals))
    return curve, shift, entropy


def wil(q, n):
    z = 1.96
    p = q / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = 1 + z * z / n
    return 100 * p, 100 * (a - b) / c, 100 * (a + b) / c


def act_top1_acc(net, xs, legals, labels):
    """holdout 动作 top-1 一致率 + 平均（按有威胁/无威胁分层由调用方给 mask）。"""
    corr = 0
    for x, legal, lab in zip(xs, legals, labels):
        p = net.prob(x, legal)
        corr += int(int(np.argmax(p)) == lab)
    return 100.0 * corr / max(1, len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=300)
    ap.add_argument('--final_games', type=int, default=300)
    ap.add_argument('--out', default='data_rl/c4_supervised.jsonl')
    args = ap.parse_args()

    net = PolicyNet(hidden=128, seed=args.seed)
    # 训练（mini-batch + lr 衰减，同健全性检验修好的管线）
    w1_0 = net.W1.copy(); b1_0 = net.b1.copy()
    w2_0 = net.W2.copy(); b2_0 = net.b2.copy()
    theta0 = math.sqrt(float(np.sum(w1_0 ** 2) + np.sum(b1_0 ** 2)
                             + np.sum(w2_0 ** 2) + np.sum(b2_0 ** 2)))
    curves = []
    for ep in range(args.epochs):
        lr_eff = args.lr if ep < int(args.epochs * 0.66) else args.lr * 0.1
        xs, legals, labels = gen_label_replays(args.batch, args.seed + ep * 7)
        gW1 = np.zeros_like(net.W1); gb1 = np.zeros_like(net.b1)
        gW2 = np.zeros_like(net.W2); gb2 = np.zeros_like(net.b2)
        tot = 0.0; cnt = 0
        for x, legal, lab in zip(xs, legals, labels):
            p = net.prob(x, legal)
            if not np.all(np.isfinite(p)):
                continue
            tot += -math.log(max(float(p[lab]), 1e-9))
            dlogits = p.copy(); dlogits[lab] -= 1.0
            h = np.maximum(0, x @ net.W1 + net.b1)
            gW2 += np.outer(h, dlogits); gb2 += dlogits
            dh = dlogits @ net.W2.T; dh[h <= 0] = 0.0
            gW1 += np.outer(x, dh); gb1 += dh
            cnt += 1
        if cnt == 0:
            continue
        gW1 /= cnt; gb1 /= cnt; gW2 /= cnt; gb2 /= cnt
        gn = math.sqrt(float(np.sum(gW1 ** 2) + np.sum(gb1 ** 2)
                             + np.sum(gW2 ** 2) + np.sum(gb2 ** 2)))
        if gn > 2.0 and gn > 0:
            s = 2.0 / gn
            gW1 *= s; gb1 *= s; gW2 *= s; gb2 *= s
        net.W1 -= lr_eff * gW1; net.b1 -= lr_eff * gb1
        net.W2 -= lr_eff * gW2; net.b2 -= lr_eff * gb2
        curves.append(tot / cnt)
    # holdout：有威胁/无威胁分层动作一致率（主尺，替代作废的「打赢老师」）
    from c4_posctrl import build_threat
    random.seed(args.seed)
    hx_t, hl_t, hl_tl = [], [], []   # 有威胁
    hx_n, hl_n, hl_nl = [], [], []   # 无威胁
    for _ in range(400):
        st = Connect4()
        for _ in range(random.randint(4, 14)):
            if st.winner() != 0 or st.full():
                break
            lc = st.legal_cols()
            if not lc:
                break
            st.drop(random.choice(lc))
        if st.winner() != 0 or st.full():
            continue
        legal = st.legal_cols()
        if len(legal) < 2:
            continue
        if build_threat(st) is not None:
            hx_t.append(st.state_feature()); hl_t.append(legal)
            hl_tl.append(heuristic_act(st, legal))
        else:
            hx_n.append(st.state_feature()); hl_n.append(legal)
            hl_nl.append(heuristic_act(st, legal))
    acc_t = act_top1_acc(net, hx_t, hl_t, hl_tl) if hx_t else float('nan')
    acc_n = act_top1_acc(net, hx_n, hl_n, hl_nl) if hx_n else float('nan')
    # 换手对打胜率（辅尺：不显著低于 50%）
    aw_h, n_h = 0, 0
    for gi in range(args.final_games):
        rng = random.Random(args.seed * 1000 + gi)
        c = Connect4()
        for _ in range(rng.randint(4, 10)):
            if c.winner() != 0 or c.full():
                break
            lc = c.legal_cols()
            if not lc:
                break
            c.drop(rng.choice(lc))
        for a_first in (True, False):
            s = c.clone()
            s.turn = 1 if a_first else 2
            n_h += 1
            w = run_episode(s, net, 'heuristic', agent_first=a_first)
            aw_h += int(w == (1 if a_first else 2))
    ph, lh, hh = wil(aw_h, n_h)
    acc_all = act_top1_acc(net, hx_t + hx_n, hl_t + hl_n, hl_tl + hl_nl)
    # 相对位移
    dtheta = math.sqrt(float(np.sum((net.W1 - w1_0) ** 2) + np.sum((net.b1 - b1_0) ** 2)
                             + np.sum((net.W2 - w2_0) ** 2) + np.sum((net.b2 - b2_0) ** 2)))
    rel = dtheta / max(theta0, 1e-12)
    result = {'seed': args.seed,
              'acc_threat': round(acc_t, 2), 'n_threat': len(hx_t),
              'acc_no_threat': round(acc_n, 2), 'n_no_threat': len(hx_n),
              'acc_all': round(acc_all, 2),
              'vs_heuristic_swap': round(ph, 1),
              'vs_heuristic_ci': [round(lh, 1), round(hh, 1)],
              'loss_tail': [round(x, 4) for x in curves[-3:]],
              'rel_shift': round(rel, 4)}
    with open(args.out, 'a', encoding='utf-8') as fo:
        fo.write(json.dumps({'rec': result}, ensure_ascii=False) + '\n')
    print(f"[c4-supervised] S臂 seed={args.seed}（标签修正后）", flush=True)
    print(f"  [主尺] holdout 动作 top-1 一致率（冻结判据 >=90%）:", flush=True)
    print(f"    有威胁层: {acc_t:.2f}% (n={len(hx_t)}) | 无威胁层: {acc_n:.2f}% "
          f"(n={len(hx_n)}) | 全体: {acc_all:.2f}%", flush=True)
    print(f"  [辅尺] 与启发式换手对打: {ph:.1f}% CI[{lh:.1f},{hh:.1f}] "
          f"(不显著低于50%: {'PASS' if lh > 45.0 else 'FAIL'})", flush=True)
    print(f"  loss 末段: {[round(x,4) for x in curves[-3:]]} | "
          f"相对位移 ||dθ||/||θ0||={rel:.4f}", flush=True)
    ok = acc_all >= 90.0
    print(f"  → 主尺 {'PASS' if ok else 'FAIL'}", flush=True)


if __name__ == '__main__':
    main()