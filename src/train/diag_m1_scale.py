# -*- coding: utf-8 -*-
"""M1-1 第 0 步：量纲核查（零训练只读，2026-11-08 用户）。

问题：训练后可训参数停在随机起点附近（dt_emb 范数≈√512、m1a_head 10⁻²）；
分列黄金断言太弱（grad≠推动≠行为变）。预判 b（训练前后 argmax 改变）能否通过。

读数：
① q 绝对尺度：m1_final 的 dt_emb[3:6] 行范数、m1a_head 参数范数
② 参数推动量：θ_final 与「固定 seed 重建随机起点」的逐元素差 vs 随机起点间差异
   （若 θ_final 停在随机带内 → 训练几乎没推动）
③ 量纲比：三代累计更新实际 Δq（固定状态 q_final − q_init） vs 翻转 argmax 所需
   Δq（=|decline−cand gap|）。Δq << gap → 量纲撑不起行为改变
"""
import argparse, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def collect_states(games, tok, vocab, dev):
    from src.train.sg2_train import _snapshot, _enc
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    states = []
    for gi in range(games):
        rng = random.Random(92000 + gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og_wx = base.wuxie
        def wx(game, p, ev):
            card = ev.get('card')
            harmful = bool(card) and card.name in (
                'nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
                'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
                'binglinchengxia', 'lebu')
            user = ev.get('player')
            targets = ev.get('targets') or []
            rel = any(t is p or (t and t.identity == p.identity) for t in targets)
            if not (harmful and rel and not (user and user.identity == p.identity)):
                return og_wx(game, p, ev)
            rec = _snapshot(game, p)
            st = rec['state']
            hs = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                   str(c.get('suit') or ''),
                                                   str(c.get('name'))))
            cidx = [i for i, h in enumerate(hs) if h.get('name') == 'wuxie']
            if not cidx:
                return og_wx(game, p, ev)
            e = _enc(rec, tok, vocab, dev)
            if e is not None:
                t, m, hp = e
                hp_abs = hp[0]
                nv = int((hp_abs >= 0).sum())
                nc = min(len(cidx) + 1, nv)
                cp = torch.full((1, nc), -1, dtype=torch.long).to(dev)
                for j, ci in enumerate(cidx[:max(0, nc - 1)]):
                    cp[0, j] = int(hp_abs[ci].item())
                cp[0, nc - 1] = -2
                cm = torch.ones((1, nc), dtype=torch.long).to(dev)
                states.append((t.cpu(), m.cpu(), cp.cpu(), cm.cpu(), nc))
            return og_wx(game, p, ev)
        base.wuxie = wx
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=40)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'm1_1', 'm1_final.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet

    tok = Tokenizer(vocab)
    dev = args.device
    ck = torch.load(args.v6, map_location='cpu')
    states = collect_states(args.games, tok, vocab, dev)
    print(f"===== M1-1 量纲核查（{len(states)} 状态）=====")

    # ① q 绝对尺度：m1_final 的 dt_emb[3:6] 行范数 + m1a_head 参数
    final_sd = torch.load(args.ckpt, map_location='cpu')
    de = final_sd['dt_emb.weight'] if 'dt_emb.weight' in final_sd else None
    if de is not None:
        print("① dt_emb 行范数 3/4/5:",
              [f"{de[i].norm().item():.2f}" for i in (3, 4, 5)],
              f"(理论√512≈{math.sqrt(512):.2f})")
    for k in ('m1a_head.0.weight', 'm1a_head.2.weight', 'm1a_head.2.bias'):
        if k in final_sd:
            print(f"   {k} absmax = {final_sd[k].abs().max().item():.4f}")

    # 数据张量（m1_final 建 qnet_final）
    def build(sd, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        q = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        own = q.state_dict()
        for kk, vv in ck.items():                    # v6 基础（缺失键随机）
            if kk in own and vv.shape == own[kk].shape:
                own[kk] = vv
        for kk, vv in sd.items():                    # 覆盖训练后
            if kk in own and vv.shape == own[kk].shape:
                own[kk] = vv
        q.load_state_dict(own, strict=False)
        q.eval()
        return q

    q_final = build(final_sd)
    # ② 参数推动量：θ_final vs 各 seed 重建起点（仅 dt_emb[3:6]+m1a_head 可比）
    def sub(net_a, net_b):
        tot = 0.0
        parts = {}
        for (na, pa), (nb, pb) in zip(net_a.named_parameters(), net_b.named_parameters()):
            if not (na.startswith('dt_emb') or na.startswith('m1a_head')):
                continue
            d = (pa.float() - pb.float()).abs()
            parts[na] = d.mean().item()
            tot += d.mean().item()
        return tot, parts

    print("② 参数推动量（θ_final − 重建随机起点，逐元素均值差）:")
    init_pairs = []
    for sd in range(args.seeds):
        q_init = build({}, seed=1000 + sd)          # 随机 m1a_head/dt_emb
        tot, parts = sub(q_final, q_init)
        init_pairs.append((tot, parts))
        print(f"   seed{sd}: 总 {tot:.5f} | m1a_head.2.weight {parts.get('m1a_head.2.weight', 0):.5f} "
              f"| dt_emb[3:6] {parts.get('dt_emb.weight', 0):.5f}")
    # 随机带宽度（重建起点 A vs B）
    qa = build({}, seed=700)
    qb = build({}, seed=701)
    tot_ab, _ = sub(qa, qb)
    print(f"   随机起点间距（seedA vs B）: {tot_ab:.5f}  → "
          f"{'θ_final 停在随机带内（训练几乎未推动）' if all(t < tot_ab * 1.5 for t, _ in init_pairs) else 'θ_final 超出随机带（有推动）'}")

    # ③ 量纲比：三代实际 Δq vs 翻转所需 |gap|
    dqs, gaps = [], []
    with torch.no_grad():
        for t, m, cp, cm, nc in states:
            if nc < 2:
                continue
            qf = q_final(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                         decision_type=torch.tensor([4]).to(dev))[0]
            af = int(qf.argmax().item())
            qa2 = qa(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),   # 随机起点 A
                     decision_type=torch.tensor([4]).to(dev))[0]
            aa = int(qa2.argmax().item())
            dqs.append(abs(qf[af].item() - qa2[aa].item()))
            gap = abs(qf[nc - 1].item() - qf[:nc - 1].max().item())
            gaps.append(gap)
    dq_med = statistics.median(dqs)
    gap_med = statistics.median(gaps)
    print(f"③ 量纲比：三代实际 Δq 中位 {dq_med:.5f} | 翻转 argmax 所需 |gap| 中位 {gap_med:.5f}")
    if dq_med < 0.3 * gap_med:
        print("   → Δq << gap：优化量纲撑不起行为改变（b 大概率不过）→ M3 先验方向")
    elif dq_med > 3 * gap_med:
        print("   → Δq >> gap：量纲足够，b 取决于方向性（跑 b 验证）")
    else:
        print(f"   → Δq 与 gap 同量级（比 {dq_med/gap_med:.2f}x），b 需实测")


if __name__ == '__main__':
    main()