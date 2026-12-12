# -*- coding: utf-8 -*-
"""M1-1 b 行为可变性：状态翻转率（零训练，2026-11-08 用户）。

用已存 init ckpt（m1_init.pt）与 final ckpt（m1_final.pt），在 held-out wuxie
候选状态上对比训练前后 argmax：翻转率 = argmax 改变的占比。
b 三项里可立即执行的一项；跨 seed 复现需多 seed 训练（标记为需训练项）。

判读：
  翻转率 > 0 且状态间分化 → 训练确实改变了行为（行为可变性初证）
  翻转率 = 0             → 参数动了但 argmax 未变（量纲够但行为不变，回查梯度落点/方向）
"""
import argparse, os, random, statistics, sys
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
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--init', default=os.path.join(ROOT, 'data_rl', 'm1_1', 'm1_init.pt'))
    ap.add_argument('--final', default=os.path.join(ROOT, 'data_rl', 'm1_1', 'm1_final.pt'))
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

    def build(sd):
        q = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        own = q.state_dict()
        for kk, vv in ck.items():
            if kk in own and vv.shape == own[kk].shape:
                own[kk] = vv
        for kk, vv in sd.items():
            if kk in own and vv.shape == own[kk].shape:
                own[kk] = vv
        q.load_state_dict(own, strict=False)
        q.eval()
        return q

    q_init = build(torch.load(args.init, map_location='cpu'))
    q_fin = build(torch.load(args.final, map_location='cpu'))

    flips = 0
    rows = []
    with torch.no_grad():
        for t, m, cp, cm, nc in states[:200]:
            qi = q_init(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                        decision_type=torch.tensor([4]).to(dev))[0]
            qf = q_fin(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                       decision_type=torch.tensor([4]).to(dev))[0]
            ai = int(qi.argmax().item())
            af = int(qf.argmax().item())
            flips += int(ai != af)
            rows.append((nc, ai, af, int(ai != af)))
    n = len(rows)
    print(f"===== b 行为可变性：状态翻转率（{n} 状态，init vs final）=====")
    print(f"argmax 翻转: {flips}/{n} = {100*flips/max(1,n):.1f}%")
    # 按 nc 分层
    by_nc = {}
    for nc, ai, af, fl in rows:
        by_nc.setdefault(nc, [0, 0])
        by_nc[nc][0] += fl
        by_nc[nc][1] += 1
    print("按候选槽数分层翻转率:", {k: f"{100*v[0]/max(1,v[1]):.0f}%" for k, v in sorted(by_nc.items())})
    # decline 槽（nc-1）翻转
    dec_f = sum(1 for nc, ai, af, _ in rows if af == nc - 1)
    print(f"训练后 argmax 落 decline 槽: {100*dec_f/max(1,n):.0f}%"
          f"（对照未训练头 decline 率，跨 seed 参考 14~89%）")
    if flips > 0 and len(by_nc) >= 2:
        print("→ 翻转 >0 且按状态分化 → 训练确实改变行为（行为可变性初证）")
    elif flips > 0:
        print("→ 翻转 >0 但集中在单一 nc → 需细看状态分化")
    else:
        print("→ 翻转 = 0：参数动了但 argmax 未变 → 回查梯度落点/方向性")


if __name__ == '__main__':
    main()