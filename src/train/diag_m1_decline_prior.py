# -*- coding: utf-8 -*-
"""M1-1 先验诊断：decline 槽是否天然最高（2026-11-08 用户指定，零训练）。

区分「实现偏置」（decline 槽=[SELF] 表征 + 未训练头随机 → decline 天然 argmax）
与「信号上限」（训练从非偏置学到 wuxie 恒 decline）。

方法：同一批 held-out wuxie 候选状态（cand_pos+decline），
  A = v6 原始权重（m1a_head/dt_emb 随机初始化，未训练）
  B = m1_final.pt（训练后）
统计各自 argmax 选 decline 的占比；A≈100% → 实现偏置；A 低 B 高 → 训练学出常数。
"""
import argparse, os, random, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=40)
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
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device

    # 收集 wuxie 候选状态（dt=4，cand_pos 前 n-1 张无懈 + decline）
    states = []
    from src.train.sg2_train import _snapshot, _enc
    for gi in range(args.games):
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
                states.append((t.cpu(), m.cpu(), cp.cpu(), cm.cpu()))
            return og_wx(game, p, ev)
        base.wuxie = wx
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue

    print(f"===== 先验诊断：decline 槽是否天然最高（wuxie 候选状态 {len(states)} 个）=====")

    def eval_net(qnet, tag):
        dec = 0
        vals = []
        with torch.no_grad():
            for t, m, cp, cm in states[:200]:
                q = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                         decision_type=torch.tensor([4]).to(dev))[0]
                ch = int(q.argmax().item())
                is_dec = int(ch == cp.size(1) - 1)
                dec += is_dec
                vals.append((q[ch].item(), is_dec))
        uniq = set(v for _, v in vals)
        print(f"{tag}: decline 选率 {100*dec/max(1,len(vals)):.0f}% ({dec}/{len(vals)}) | "
              f"取值多样性 {'常数' if len(uniq)==1 else '混合'}", flush=True)
        return dec / max(1, len(vals))

    # A = v6 原始（m1a_head/dt_emb 随机，未训练）
    qa = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qa.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qa.load_state_dict(own, strict=False)   # 缺失参数保持随机初始化
    qa.eval()
    r_a = eval_net(qa, 'A=未训练头(v6随机)')

    # B = 训练后 m1_final
    qb = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ownb = qb.state_dict()
    for k, v in ck.items():
        if k in ownb and v.shape == ownb[k].shape:
            ownb[k] = v
    m1s = torch.load(args.ckpt, map_location='cpu')
    for k, v in m1s.items():
        if k in ownb and v.shape == ownb[k].shape:
            ownb[k] = v
    qb.load_state_dict(ownb, strict=False)
    qb.eval()
    r_b = eval_net(qb, 'B=训练后(m1_final)')

    print("判读：")
    if r_a >= 0.99:
        print("→ 未训练头 decline 已 100% → decline 槽[sELF 表征]+随机初始化天然最高 = 实现偏置坐实")
    elif r_a < 0.5 and r_b >= 0.9:
        print("→ 未训练 decline 低、训练后高 → 训练确实学出常数（非初始化偏置）")
    elif r_a >= 0.5 and r_b >= 0.8:
        print("→ 未训已偏高、训练后更高 → 部分偏置 + 训练强化（需拆分）")
    else:
        print(f"→ 混合形态（未训 {100*r_a:.0f}% / 训后 {100*r_b:.0f}%），需额外状态分层")


if __name__ == '__main__':
    main()