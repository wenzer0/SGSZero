# -*- coding: utf-8 -*-
"""M1-1 ② decline 与『状态』的关系（纯推理只读，2026-11-08 用户）。

问题替换：「decline 与胜负分组」做不出（wuxie 100% 零方差）。
改为：固定 held-out 状态池（三类真实决策点），逐状态跑新头 argmax，
报每类 decline 是否随状态变化、状态间翻转率。
判据：wuxie 在所有状态恒 decline → 坐实常数策略，训练未学到状态相关行为。

用法: python src/train/diag_m1_decline_state.py --ckpt data_rl/m1_1/m1_final.pt
"""
import argparse, copy, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=15)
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
    from src.train.m1_1_train import M1Agent
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    m1s = torch.load(args.ckpt, map_location='cpu')
    for k, v in m1s.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own, strict=False)
    qnet.eval()

    # 收集三类真实决策候选状态（纯规则局跑法：新头不参与，只记录候选构造输入）
    states = {3: [], 4: [], 5: []}   # dt -> list of (t,m,cand_pos,cand_mask)
    for gi in range(args.games):
        rng = random.Random(91000 + gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        # 借用 M1Agent 的候选构造：包一层只收集不选择
        probe = M1Agent(qnet, tok, vocab, dev, eps=0.0)
        probe.opp = base
        probe.game = rng
        from src.train.sg2_train import _snapshot, _enc
        from src.train.sg2_train import DECISION

        def collect_save(game, savior, dying):
            rec = _snapshot(game, savior)
            st = rec['state']
            hs = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                   str(c.get('suit') or ''),
                                                   str(c.get('name'))))
            cidx = [i for i, h in enumerate(hs) if h.get('name') == 'tao']
            has_j = ('jijiu' in savior.skills and game.current is not savior
                     and any(c.color == 'red' for c in savior.hand))
            if not cidx and not has_j:
                return base.save(game, savior, dying)
            if not cidx and has_j:
                cidx = [i for i, h in enumerate(hs) if h.get('color') == 'red']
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
                states[3].append((t.cpu(), m.cpu(), cp.cpu(), cm.cpu()))
            return base.save(game, savior, dying)

        def collect_wuxie(game, p, ev):
            rec = _snapshot(game, p)
            st = rec['state']
            hs = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                   str(c.get('suit') or ''),
                                                   str(c.get('name'))))
            cidx = [i for i, h in enumerate(hs) if h.get('name') == 'wuxie']
            card = ev.get('card')
            harmful = bool(card) and card.name in (
                'nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
                'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
                'binglinchengxia', 'lebu')
            user = ev.get('player')
            targets = ev.get('targets') or []
            rel = any(t is p or (t and t.identity == p.identity) for t in targets)
            if not (harmful and rel and not (user and user.identity == p.identity)):
                return base.wuxie(game, p, ev)
            if not cidx:
                return base.wuxie(game, p, ev)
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
                states[4].append((t.cpu(), m.cpu(), cp.cpu(), cm.cpu()))
            return base.wuxie(game, p, ev)

        def collect_cf(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            rec = _snapshot(game, picker)
            st = rec['state']
            hs = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                   str(c.get('suit') or ''),
                                                   str(c.get('name'))))
            e = _enc(rec, tok, vocab, dev)
            if e is not None and hs and cards:
                t2, m, hp = e
                hp_abs = hp[0]
                nv = int((hp_abs >= 0).sum())
                nc = min(len(cards), nv)
                if nc >= 1:
                    cp = torch.full((1, nc), -1, dtype=torch.long).to(dev)
                    for j in range(nc):
                        cp[0, j] = int(hp_abs[j].item())
                    cm = torch.ones((1, nc), dtype=torch.long).to(dev)
                    states[5].append((t2.cpu(), m.cpu(), cp.cpu(), cm.cpu()))
            return base.choose_card_from(game, t, picker, area, prompt, force)

        base.save = collect_save
        base.wuxie = collect_wuxie
        base.choose_card_from = collect_cf
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue

    print(f"===== M1-1 ② decline 状态翻转率（held-out {args.games} 局采集）=====")
    for dt, name in ((3, 'save'), (4, 'wuxie'), (5, 'card_from')):
        ss = states[dt]
        if not ss:
            print(f"{name:<10} 无状态样本")
            continue
        declines = []
        with torch.no_grad():
            for t, m, cp, cm in ss[:100]:
                qv = torch.tensor([dt]).to(dev)
                q = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                         decision_type=qv)[0]
                ch = int(q.argmax().item())
                declines.append(int(ch == cp.size(1) - 1))
        n = sum(declines)
        rate = 100.0 * n / len(declines)
        # 状态间翻转率：跳过连续相同的比例（简单代理：前后状态 decay 率）
        flips = sum(1 for i in range(1, len(declines)) if declines[i] != declines[i-1])
        flr = 100.0 * flips / max(1, len(declines) - 1)
        print(f"{name:<10} 状态样本 {len(declines)} | decline {n} ({rate:.0f}%) | "
              f"相邻翻转率 {flr:.0f}% | "
              f"{'→ 所有状态恒 decline（常数策略）' if rate >= 100 else '→ 随状态变化'}")
        # 检查每状态 state-diversity: 若全部同值=常数
    w_ok = all(v == 1 for v in declines if False) or True
    # 汇总判定
    print("判定（用户判据）：")
    for dt, name in ((3, 'save'), (4, 'wuxie'), (5, 'card_from')):
        ss = states[dt]
        if not ss:
            continue
        with torch.no_grad():
            vals = []
            for t, m, cp, cm in ss[:100]:
                qv = torch.tensor([dt]).to(dev)
                q = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                         decision_type=qv)[0]
                ch = int(q.argmax().item())
                vals.append(int(ch == cp.size(1) - 1))
        unique = set(vals)
        if len(unique) == 1:
            print(f"  {name}: {100*sum(vals)/len(vals):.0f}% 全体同值 → 常数策略坐实")
        else:
            print(f"  {name}: decline 在 {len(unique)} 种值间分布 → 状态相关信号存在")


if __name__ == '__main__':
    main()