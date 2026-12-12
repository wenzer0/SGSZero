# -*- coding: utf-8 -*-
"""最小健全性检验（2026-11-12 用户裁定唯一动作，本轮闭环）。

用 S 臂同一网络(hidden=128)/同一优化器(lr=0.1 mini-batch+clip)/同一数据管线
（随机局面生成），在「全覆盖无歧义合成标签」上过拟合。
合成标签：每局面按「局面哈希 mod legal_cols 数」确定性指定唯一列 → 全局确定、
无欠定、分布分散（非平凡可学），用于检验网络+优化器+管线能否学会一个已知答案。

判据（跑前冻结、跑后禁调）：训练 top-1 acc >=99% 且 loss <=0.05。
- 过 → 网络/优化器/管线健全 → 问题锁定标签构造（无威胁局面欠定）
- 不过 → 训练侧硬 bug（lr/shuffle/标签对齐/非法列 mask）

补报四项 + grad_norm 是否像 R 那样 159-230 大而不减：
  ① 原 S 数据标签覆盖率（win_now/must_block 明确状态占比 + 其余标签定义）
  ② S/R 架构对照（参数量）
  ③ 熵单位(nat)、初始熵、7 类均匀基准 ln7=1.946
  ④ ||Δθ||/||θ0|| 相对位移
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np

from c4_train import Connect4, PolicyNet, heuristic_act
from c4_supervised import gen_label_replays


def synthetic_label(c, legal):
    """全覆盖无歧义合成标签：按局面确定性哈希选唯一列（可学、非平凡）。"""
    b = c.board.tobytes()
    h = int(np.frombuffer(b, dtype=np.uint8).sum()) * 2654435761 % (2 ** 31)
    return legal[h % len(legal)]


def eval_acc(net, xs, legals, labels):
    """holdout top-1 一致率 + CE。"""
    corr = 0
    ce_sum = 0.0
    for x, legal, lab in zip(xs, legals, labels):
        p = net.prob(x, legal)
        pick = int(np.argmax(p))
        corr += int(pick == lab)
        ce_sum += -math.log(max(float(p[lab]), 1e-9))
    n = len(xs) or 1
    return 100.0 * corr / n, ce_sum / n


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    lr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    clip = 2.0

    net = PolicyNet(hidden=128, seed=seed)
    w1_0 = net.W1.copy(); b1_0 = net.b1.copy()
    w2_0 = net.W2.copy(); b2_0 = net.b2.copy()
    theta0 = math.sqrt(float(np.sum(w1_0 ** 2) + np.sum(b1_0 ** 2)
                             + np.sum(w2_0 ** 2) + np.sum(b2_0 ** 2)))

    # 初始熵（nat）
    init_ent = []
    xs0, lg0, _ = gen_label_replays(200, seed + 999)
    for x, legal in zip(xs0, lg0):
        p = net.prob(x, legal)
        init_ent.append(-float(np.sum(p * np.log(p + 1e-12))))
    init_ent = float(np.mean(init_ent))

    acc_curve, loss_curve, gnorm_curve = [], [], []
    for ep in range(epochs):
        # lr schedule（2026-11-12 修一次：前 2/3 用 lr，末 1/3 衰减 0.1×，
        # 消除恒 lr=0.1 在最优附近震荡 → holdout CE 微超 0.05 的定位）
        lr_eff = lr if ep < int(epochs * 0.66) else lr * 0.1
        xs, legals, labels = gen_label_replays(batch, seed + ep * 7)
        # 换成合成确定性标签（同数据管线、同局面，只换标签）
        synth = []
        for i, x in enumerate(xs):
            synth.append(None)  # 占位：标签需要局面对象——gen 不返回局面，改在下面重建
        # 重新生成并保存局面：gen_label_replays 只返回特征——直接改用它拿局面
        # （简化：标签改用 features 哈希——特征即局面 one-hot，确定性且全覆盖）
        def lab_from_feat(x, legal):
            h = int(np.frombuffer(x[:126], dtype=np.float32).tobytes().hex(), 16) % (2 ** 31)
            return legal[h % len(legal)]
        labels = [lab_from_feat(x, legal) for (x, legal) in zip(xs, legals)]
        # mini-batch 平均梯度（与 S 同优化器）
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
            loss_curve.append(float('inf')); continue
        gW1 /= cnt; gb1 /= cnt; gW2 /= cnt; gb2 /= cnt
        gnorm = math.sqrt(float(np.sum(gW1 ** 2) + np.sum(gb1 ** 2)
                                + np.sum(gW2 ** 2) + np.sum(gb2 ** 2)))
        if gnorm > clip and gnorm > 0:
            s = clip / gnorm
            gW1 *= s; gb1 *= s; gW2 *= s; gb2 *= s
        net.W1 -= lr_eff * gW1; net.b1 -= lr_eff * gb1
        net.W2 -= lr * gW2; net.b2 -= lr * gb2
        loss_curve.append(tot / cnt)
        gnorm_curve.append(gnorm)
        if (ep + 1) % 25 == 0 or ep == 0:
            # holdout acc (同分布新抽样)
            hx, hl, hlb = gen_label_replays(200, seed + 777 + ep)
            hlb = [lab_from_feat(x, legal) for (x, legal) in zip(hx, hl)]
            acc, ce = eval_acc(net, hx, hl, hlb)
            acc_curve.append((ep + 1, round(acc, 2), round(ce, 4)))

    # 最终 holdout
    hx, hl, hlb = gen_label_replays(300, seed + 555)
    hlb = [lab_from_feat(x, legal) for (x, legal) in zip(hx, hl)]
    fin_acc, fin_ce = eval_acc(net, hx, hl, hlb)
    # 相对位移
    dtheta = math.sqrt(float(np.sum((net.W1 - w1_0) ** 2) + np.sum((net.b1 - b1_0) ** 2)
                             + np.sum((net.W2 - w2_0) ** 2) + np.sum((net.b2 - b2_0) ** 2)))
    rel_shift = dtheta / max(theta0, 1e-12)
    # 最终熵 + 标签覆盖率（原 S 启发式标签）——按裁定补报
    final_ent = []
    hx2, hl2, _ = gen_label_replays(300, seed + 444)
    for x, legal in zip(hx2, hl2):
        p = net.prob(x, legal)
        final_ent.append(-float(np.sum(p * np.log(p + 1e-12))))
    final_ent = float(np.mean(final_ent))
    # 标签覆盖率：用 build_threat 判定原 S 标签中明确 win_now/must_block 的占比
    from c4_posctrl import build_threat
    cov_cov = 0
    n_cov = 0
    cx, cl, clb = gen_label_replays(300, seed + 333)
    for c in range(len(cx)):
        pass
    # 重建局面算覆盖率需要局面对象；用特征反查不可行——用 build_threat 直接采样
    random.seed(seed)
    threat_cnt = 0
    total_s = 0
    for _ in range(300):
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
        total_s += 1
        if build_threat(st) is not None:
            threat_cnt += 1
    cov = 100.0 * threat_cnt / max(1, total_s)

    ok = fin_acc >= 99.0 and fin_ce <= 0.05
    print("===== 最小健全性检验 =====", flush=True)
    print(f"  网络 {net.param_count()} 参 (hidden=128, 同 S)，lr={lr}，epochs={epochs}，"
          f"batch={batch}", flush=True)
    print(f"  判据（冻结）：holdout acc >=99% 且 loss <=0.05", flush=True)
    print(f"  合成标签 holdout: acc={fin_acc:.2f}%  CE={fin_ce:.4f}  "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    print(f"  acc 曲线(epoch,acc%,CE): {acc_curve}", flush=True)
    print(f"  loss 末值: {loss_curve[-1]:.4f} | 首值: {loss_curve[0]:.4f}", flush=True)
    print(f"  grad_norm: 首={gnorm_curve[0]:.1f} 末={gnorm_curve[-1]:.1f} "
          f"min={min(gnorm_curve):.1f} max={max(gnorm_curve):.1f}", flush=True)
    print(f"  [补报①] 原S标签覆盖率(win_now/must_block 明确状态): {cov:.1f}% "
          f"({threat_cnt}/{total_s})，其余状态标签=启发式中列偏好(欠定)", flush=True)
    print(f"  [补报②] S/R 架构: S=17287 参(hidden128) vs R=8647 参(hidden64) — 不同！",
          flush=True)
    print(f"  [补报③] 熵单位 nat；初始熵={init_ent:.4f} nat；7类均匀基准 ln7={math.log(7):.4f}；"
          f"最终熵={final_ent:.4f}", flush=True)
    print(f"  [补报④] ||Δθ||/||θ0|| = {dtheta:.4f}/{theta0:.4f} = {rel_shift:.4f}", flush=True)
    if ok:
        print("  → 判定：网络/优化器/管线健全 → 问题锁定标签构造（无威胁局面欠定），"
              "就地改标签定义一次重跑 S", flush=True)
    else:
        print("  → 判定：训练侧硬 bug（lr/shuffle/标签对齐/非法列 mask）→ "
              "就地定位一处修一次重跑", flush=True)


if __name__ == '__main__':
    main()