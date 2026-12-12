# -*- coding: utf-8 -*-
"""M3 respond 新目标监督头训练（2026-11-10 用户裁定最简方案）。

目标：验证 respond「是否响应」二元目标上有没有可学信号（先验 MI 0.145bit 是初步证据，
监督训练是最终判据）。最简方案：监督标签 + 冻结 v6 主干 + 零初始化增量头。
判据：验证集准确率显著 > 常数基线（max(40%,60%)=60%）才说明学到状态相关信号；
停在常数基线 → 该目标无可学信号（M1a 91.8% 常数同型风险）。

数据：规则 AI 对弈采集 respond 有效决策点（有牌可出才记录）→ (编码, 是否响应)。
决策类型 = DECISION['respond']=1（dt_emb 只放行 1 行；候选即二元出/不出，
走 respond 的 m1a_head 路径，简化：直接用 dt=1 的单候选输出做二分类）。
"""
import argparse, os, random, sys, time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    arg = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, _snapshot, _enc, DECISION
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = arg.device
    base = torch.load(arg.v6, map_location='cpu')

    torch.manual_seed(1234)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    own = qnet.state_dict()
    for k, v in base.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    # 零初始化增量头（m1a_head 全零 + dt_emb respond 行放行；其余冻结）
    for m in qnet.m1a_head.modules():
        if isinstance(m, torch.nn.Linear):
            m.weight.data.zero_(); m.bias.data.zero_()
    qnet.load_state_dict(own, strict=False)
    qnet.eval()
    for name, p in qnet.named_parameters():
        p.requires_grad = False
    for name, p in qnet.named_parameters():
        if name.startswith('m1a_head'):
            p.requires_grad = True
    qnet.dt_emb.weight.requires_grad = True
    # hook：只放行 dt_emb row1（respond）
    mask = torch.zeros_like(qnet.dt_emb.weight)
    mask[1] = 1.0
    qnet.dt_emb.weight.register_hook(lambda g: g * mask)
    opt = torch.optim.Adam([p for p in qnet.parameters() if p.requires_grad], lr=arg.lr)

    # 采集 respond 有效决策点（标签 = 是否响应）
    X = []
    y = []
    for gi in range(arg.games):
        rng = random.Random(90000 + gi)
        b0 = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=b0, mode='normal')
        g.recorder = None
        og = b0.respond

        def crs(game, p, card_spec, prompt='', evt='respond'):
            # card_spec 是 dict {'name': 'shan'}（RuleAI.respond 里 need=card_spec.get('name')）
            need = card_spec.get('name') if isinstance(card_spec, dict) else card_spec
            has = any(c.name == need for c in p.hand)
            r = og(game, p, card_spec, prompt, evt)
            if has and p.identity == 'zhu':
                rec = _snapshot(game, p)
                e = _enc(rec, tok, vocab, dev)
                if e is not None:
                    t, m, hp = e
                    X.append((t.detach().cpu(), m.detach().cpu(),
                              torch.tensor([[1]], dtype=torch.long)))  # respond 单候选=出
                    y.append(1 if r else 0)
            return r
        b0.respond = crs
        g.strat = b0
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass

    n = len(y)
    pos = sum(y)
    print("===== M3 respond 监督头（%d 点 / %d 局，正例 %d = %.0f%%）====="
          % (n, arg.games, pos, 100 * pos / max(1, n)))
    if n < 100:
        print("样本过少，加局数重跑"); return
    # 常数基线 = 多数类
    base_acc = 100 * max(pos, n - pos) / n
    print(f"常数基线 acc = {base_acc:.1f}%（多数类）")

    # 训练/验证 80/20
    idx = list(range(n))
    random.Random(777).shuffle(idx)
    n_tr = int(n * 0.8)
    tr, va = idx[:n_tr], idx[n_tr:]
    Xtr = [(X[i][0], X[i][1], X[i][2]) for i in tr]
    ytr = torch.tensor([y[i] for i in tr], device=dev)
    Xva = [(X[i][0], X[i][1], X[i][2]) for i in va]
    yva = torch.tensor([y[i] for i in va], device=dev)

    def batch_iter(xs, ys, bs):
        m_ = len(ys)
        for st in range(0, m_, bs):
            bxs = xs[st:st + bs]
            bys = ys[st:st + bs]
            # t/m 长度随手牌序列变化 → 按 batch 内最长 pad（右 pad 0，mask 补 False）
            maxl = max(b[0].shape[1] for b in bxs)
            t = torch.zeros(len(bxs), maxl, dtype=torch.long).to(dev)
            mm = torch.zeros(len(bxs), maxl, dtype=torch.bool).to(dev)
            for i, b in enumerate(bxs):
                bn = b[0].shape[1]
                t[i, :bn] = b[0].squeeze(0)
                mm[i, :bn] = b[1].squeeze(0)
            cp = torch.cat([b[2] for b in bxs], dim=0).to(dev)   # 各 (1,1) → cat → (B,1)
            cm = torch.ones_like(cp).to(dev)
            yield t, mm, cp, cm, bys

    for ep in range(arg.epochs):
        qnet.train()
        tot, ok = 0, 0
        for t, mm, cp, cm, bys in batch_iter(Xtr, ytr, arg.batch):
            qv = qnet(t, mm, cp, cm, decision_type=torch.tensor([1] * t.size(0)).to(dev))
            logit = qv.reshape(-1)
            p1 = torch.sigmoid(logit)
            loss = torch.nn.functional.binary_cross_entropy(
                p1, bys.float(), reduction='mean')
            opt.zero_grad()
            loss.backward()
            opt.step()
        # 验证
        qnet.eval()
        with torch.no_grad():
            vok = 0
            for t, mm, cp, cm, bys in batch_iter(Xva, yva, 256):
                qv = qnet(t, mm, cp, cm, decision_type=torch.tensor([1] * t.size(0)).to(dev))
                pred = (torch.sigmoid(qv.reshape(-1)) >= 0.5).long()
                vok += int((pred == bys).sum().item())
        vacc = 100 * vok / len(yva)
        if ep % 3 == 0 or ep == arg.epochs - 1:
            print(f"  ep{ep} val_acc {vacc:.1f}%")
    print(f"最终验证 acc {vacc:.1f}% vs 常数基线 {base_acc:.1f}%")
    if vacc > base_acc + 3:
        print("→ 显著超常数基线：respond 目标有可学信号，监督头起步成立")
    elif vacc > base_acc + 1:
        print("→ 微弱超基线，边缘（需扩数据/调优）")
    else:
        print(f"→ 未超常数基线（{vacc:.1f} vs {base_acc:.1f}）：该目标无可学信号（M1a 同型）")


if __name__ == '__main__':
    main()