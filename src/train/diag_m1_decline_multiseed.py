# -*- coding: utf-8 -*-
"""M1-1 跨 seed decline 先验补测（零训练只读，2026-11-08 用户）。

上一版单 seed、无量化无区分力。补：
- ≥3 个 seed 的 QNet 随机初始化，各自报 wuxie decline 选率 + decline 槽 vs
  候选牌槽的 logit gap（量化线）
- 报 66 状态候选槽数 nc 分布（nc 恒 2 会让「66 状态」名不副实）
判读：
  全 seed decline≈100% + gap 明显正 → [SELF] 表征结构性偏置（非随机权重偶然）
  各 seed decline 分散 → 单 seed 偶然，偏置未坐实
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
    states = []               # (t,m,cp,cm,nc)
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
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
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

    # nc 分布
    nc_dist = {}
    for s in states:
        nc = s[4]
        nc_dist[nc] = nc_dist.get(nc, 0) + 1
    print(f"===== 跨 seed decline 先验补测（{len(states)} 状态，seed x{args.seeds}）=====")
    print(f"候选槽数 nc 分布: {dict(sorted(nc_dist.items()))}")
    if len(nc_dist) == 1 and list(nc_dist.keys()) == [2]:
        print("  ⚠ nc 恒为 2 → '多状态'名不副实（每状态只有 1 候选+decline），见用户 c）")

    rows = []
    for sd in range(args.seeds):
        torch.manual_seed(1000 + sd)
        q = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        own = q.state_dict()
        for k, v in ck.items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
        q.load_state_dict(own, strict=False)   # m1a_head/dt_emb 该 seed 随机
        q.eval()
        dec = 0
        gaps = []
        with torch.no_grad():
            for t, m, cp, cm, nc in states:
                qq = q(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                       decision_type=torch.tensor([4]).to(dev))[0]
                ch = int(qq.argmax().item())
                is_dec = int(ch == nc - 1)
                dec += is_dec
                # gap = decline 槽 q - 候选牌槽 q 最大值（正 = decline 更高）；仅 nc>=2 状态
                if nc >= 2:
                    cand_max = qq[:nc - 1].max().item()
                    gaps.append(qq[nc - 1].item() - cand_max)
        rate = 100.0 * dec / max(1, len(states))
        gap_mean = statistics.mean(gaps)
        rows.append((sd, rate, gap_mean))
        print(f"seed{sd}: decline 选率 {100*dec/len(states):.0f}% ({dec}/{len(states)}) | "
              f"decline-候选 gap 均值 {gap_mean:+.4f}（正=decline 更高）")

    rates = [r[1] for r in rows]
    if all(r >= 99 for r in rates):
        print("→ 全 seed decline≈100% + gap 一致为正 → [SELF] 表征结构性偏置（非随机权重偶然）")
    elif max(rates) - min(rates) > 30:
        print("→ 各 seed decline 分散 → 单 seed 偶然，结构性偏置未坐实")
    else:
        print(f"→ decline 选率 {min(rates):.0f}~{max(rates):.0f}%，部分 seed 偏低 → 需更多 seed/分层")


if __name__ == '__main__':
    main()