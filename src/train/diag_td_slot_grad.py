# -*- coding: utf-8 -*-
"""R8 纯梯度诊断（30 分钟，不训练、不改逻辑，只打印）。

固定一个 batch 的 discard 样本，检查 TD 主项对 m1a_head 输出 q（24 槽）的梯度：
  ① 被弃槽之间梯度是否完全相等（max-min < 1e-6）
  ② 保留槽梯度是否恒为 0
  ③ ‖grad_BCE‖ / ‖grad_TD‖ = ?（量化排序梯度有多弱）
判据：
  ①② 成立 → 坐实「q_sa=mean 让 TD 对槽间排序零梯度」→ 七轮无响应共同根因
  ①② 不成立 → 回到回报设计线
用法: python src/train/diag_td_slot_grad.py --games 3 --max-sample 8
"""
import argparse, copy, os, random, statistics, sys, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=3)
    ap.add_argument('--max-sample', type=int, default=8)
    ap.add_argument('--ckpt-v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--head-orig', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc, DECISION)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = 'cpu'
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt_v6, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    ex = torch.load(args.head_orig, map_location='cpu')
    sd = qnet.state_dict()
    for k, v in ex.items():
        if k in sd and v.shape == sd[k].shape:
            sd[k].copy_(v)
    qnet.eval()

    # 收集固定 discard 样本：rollout（m1a_on=True，用头决策，自对弈状态）
    samples = []   # (t, m, hp24, n_h, pick, rl)
    for gi in range(args.games):
        rng = random.Random(7000 + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(qnet, tok, vocab, ReplayBuffer(8), dev, tau=0.0, n_step=3)
        agent.opp = base
        agent.m1a_on = True
        agent.m1a_respond_on = False
        agent._gid = gi + 1
        agent._disc_k = 0
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        g.strat = IdentityStrat(agent, base)   # 地主走 agent（hook 必达）
        g.recorder = None
        # hook：决策时刻直接捕获 (hp24, pick, rl)——决策后 self.prev 持最新一条
        orig_cd = agent.choose_discard
        def cd(game, p, num, area='h', prompt=''):
            rec = _snapshot(game, p)
            e = _enc(rec, tok, vocab, dev)
            pre = None
            if e is not None and p.identity == 'zhu':
                t, m, hp = e
                hp_abs = hp[0]
                st = rec['state']
                hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                                str(c.get('suit') or ''),
                                                                str(c.get('name'))))
                n_h = min(len(hand_sorted), int((hp_abs >= 0).sum()))
                hp24 = torch.full((1, 24), -1, dtype=torch.long)
                hp24[0, :n_h] = hp_abs[:n_h]
                pre = (t, m, hp24, n_h)
            res = orig_cd(game, p, num, area, prompt)
            if pre is not None and len(agent.prev) >= 7:
                _t, _m, _hp24, _n = pre
                _pick = agent.prev[3]
                _rl = agent.prev[6]
                samples.append((_t, _m, _hp24, _pick, _rl))
            return res
        agent.choose_discard = cd
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        agent.finalize_episode('zhu')
        if len(samples) >= args.max_sample:
            break
    random.shuffle(samples)
    samples = samples[:args.max_sample]
    print(f"固定 discard 样本 {len(samples)}", flush=True)

    # ---- 梯度分析：对每个样本手动 forward + 分离 TD / BCE 梯度 ----
    lossf = torch.nn.HuberLoss(delta=1.0)
    td_maxmin = []       # 被弃槽梯度 max-min
    td_pick_abs = []     # 被弃槽梯度 |均值|（防 max-min=0 被误读为全 0）
    keep_max = []        # 保留槽最大 |grad|
    ratio_bce_td = []
    for t, m, hp24, pick, rl in samples:
        cm = (hp24 >= 0).long()
        dt = torch.tensor([DECISION['discard']])
        n_h = int(cm.sum().item())
        picks = [p for p in pick if p < n_h] if isinstance(pick, (list, tuple)) else [int(pick)]
        keep = [j for j in range(n_h) if j not in picks]

        # q 输出 retain_grad 读 ∂loss/∂q[j]（输入 long 无需梯度）
        q = qnet(t, m, hp24, (hp24 >= 0).long(), decision_type=dt)[0]  # (24,)
        q.retain_grad()
        # --- TD 项 ---
        q_sa = q[picks].mean()
        target = torch.tensor(0.5)   # 固定标量（诊断梯度结构，不依赖值）
        td_loss = lossf(q_sa, target)
        qnet.zero_grad()
        td_loss.backward(retain_graph=True)
        g_td = q.grad.clone() if q.grad is not None else torch.zeros_like(q)
        q.retain_grad()
        # --- BCE 项（0.1×，重新 forward 得干净梯度） ---
        q2 = qnet(t, m, hp24, (hp24 >= 0).long(), decision_type=dt)[0]
        q2.retain_grad()
        bce = 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(
            q2[:n_h], torch.tensor(rl[:n_h], dtype=torch.float32))
        qnet.zero_grad()
        bce.backward(retain_graph=True)
        g_bce = q2.grad.clone() if q2.grad is not None else torch.zeros_like(q2)
        qnet.zero_grad()
        del q, q2

        # 统计
        if picks:
            g_p = g_td[picks]
            td_maxmin.append(float(g_p.max() - g_p.min()))
            td_pick_abs.append(float(g_p.abs().mean()))
        else:
            td_maxmin.append(float('nan'))
            td_pick_abs.append(float('nan'))
        keep_max.append(float(g_td[keep].abs().max()) if keep else 0.0)
        norm_td = g_td[:n_h].norm().item()
        norm_bce = g_bce[:n_h].norm().item()
        ratio_bce_td.append(norm_bce / max(1e-9, norm_td))

    def r(vals):
        return [f"{v:.3e}" for v in vals]
    print("===== R8 TD 槽间梯度诊断 =====")
    print(f"① 被弃槽梯度 max-min: {r(td_maxmin)} | 被弃槽|grad|均值: {r(td_pick_abs)}")
    print(f"   max-min 全 <1e-6 且 |grad|>0 → {'' if all(v < 1e-6 for v in td_maxmin) and all(v > 1e-9 for v in td_pick_abs if v == v) else '❌ '}"
          f"{'✅ 被弃槽梯度完全相等且非零（TD 整体平移，排序零梯度坐实）' if all(v < 1e-6 for v in td_maxmin) and all(v > 1e-9 for v in td_pick_abs if v == v) else '混合情况，逐样本看'}")
    print(f"② 保留槽最大|grad|: {r(keep_max)}")
    print(f"   全 ≈0? → {'✅ 保留槽梯度恒为 0' if all(v < 1e-6 for v in keep_max) else '❌ 保留槽梯度非零'}")
    print(f"③ ‖grad_BCE‖/‖grad_TD‖: {r(ratio_bce_td)} (mean {statistics.mean(ratio_bce_td):.2e})")
    print(f"   → 排序梯度占比 {'极小，TD 主项≈整体平移' if statistics.mean(ratio_bce_td) < 0.1 else '可观'}")


if __name__ == '__main__':
    main()
