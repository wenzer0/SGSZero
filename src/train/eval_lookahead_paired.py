# -*- coding: utf-8 -*-
"""前置验证 B：1-ply lookahead 对照（配对 argmax 300 对）。

想法（用户）：Q 有信号（旧口径 AUC 0.845，方向可信）+ Q 膨胀已修 + 不改训练
不加动作空间 → 1-ply lookahead 是比响应阶段便宜 20 倍的替代。

实现：出牌阶段，对每个合法候选动作（卡 × 目标）：
  deepcopy → 执行一步 → 用 Q 网络评估新状态（取 max Q 或决策点 argmax 的 Q）
  → 选使"下一步最优 Q"最大的动作执行。
A 组 = 原始 argmax（当前 v6）
B 组 = 1-ply lookahead（同样 v6 Q 网络）
配对 300 对，判据：
  lookahead > +3pt 且 CI 不含 0 → 走 search，响应阶段不必做
  平淡 → v6 是该动作空间顶点，收尾

用法: python src/train/eval_lookahead_paired.py --pairs 300 --ckpt data_rl/sg2_v6/dqn_final.pt
"""
import argparse
import copy
import math
import os
import random
import statistics
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class LookaheadAgent:
    """包 QNet：use_phase_action 里对候选动作做 1-ply 模拟，选使下态 Q 最优的动作。"""

    def __init__(self, qnet, tok, vocab, base, rng, dev='cpu', n_beam=6):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.base = base
        self.rng = rng
        self.dev = dev
        self.n_beam = n_beam

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _snapshot(self, game, p):
        from src.train.sg2_train import _snapshot
        return _snapshot(game, p)

    def _enc(self, rec):
        from src.train.sg2_train import _enc
        return _enc(rec, self.tok, self.vocab, self.dev)

    def _qmax(self, game, p):
        """给定状态，QArgmax 下一步的 Q 值（贪心视角看盘）。"""
        from src.train.sg2_train import _snapshot, _enc
        from engine.shared_legal import compute_legal_mask
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return -1e9
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 25), dtype=torch.long)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        lm[0, 24] = 1
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        # 排除 pass 槽：比较"下一步最好牌"而非含 pass 的全局 max（pass 偏置会污染）
        if (lm[0, :24] == 1).any():
            return q[:24][lm[0, :24] == 1].max().item()
        return q[24].item()

    def use_phase_action(self, game, p):
        from src.train.sg2_train import _snapshot, _enc
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        from engine.ai import RuleAI
        if p.identity != 'zhu':
            return self.base.use_phase_action(game, p)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return self.base.use_phase_action(game, p)
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 25), dtype=torch.long)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        lm[0, 24] = 1
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        # 候选：Q 最高的 n_beam 个合法牌（+pass）
        cand = torch.argsort(q, descending=True)
        legal_idx = [int(i) for i in cand.tolist() if i < 24 and lm[0, i] == 1]
        best_q0 = q[24].item() if lm[0, 24] == 1 else -1e9
        best_q = best_q0
        best_act = 24   # 默认 pass
        _dbg = []
        _dbg_ncand = len(legal_idx[:self.n_beam])
        _dbg_nhand = len(hand_sorted)
        for ci in legal_idx[:self.n_beam]:
            if ci >= len(hand_sorted):
                continue
            card = Card(hand_sorted[ci].get('name'), hand_sorted[ci].get('suit') or 'spade',
                        hand_sorted[ci].get('number') or 1)
            # 目标：座位序第一个合法（与基线一致）
            tgts = []
            for qq in game.alive_players():
                if qq is p:
                    continue
                try:
                    ok, _ = game.can_use(p, card, [qq], as_card=card)
                except Exception:
                    ok = False
                if ok:
                    tgts.append(qq)
                    break
            try:
                # 关键：deepcopy 前摘掉 strat——game.strat 是 IdentityStrat(la, base)，
                # 深拷贝会递归进 LookaheadAgent 的 __getattr__ 转发链 → RecursionError。
                _saved_strat = game.strat
                game.strat = None
                try:
                    g2 = copy.deepcopy(game)
                finally:
                    game.strat = _saved_strat
                g2.strat = RuleAI(rng=random.Random(1))   # 模拟用规则身体（与基线一致）
                p2 = next(x for x in g2.players if x.name == p.name)
                phys2 = next((c for c in p2.hand if c.name == card.name), None)
                if phys2 is None:
                    continue
                # tgts 必须解析为 g2 的玩家（deepcopy 后原 game 玩家对象不属于 g2）
                tgts2 = [x for x in g2.players if x.name in {t.name for t in tgts}]
                g2.use_card(p2, phys2, tgts2)
                q_next = self._qmax(g2, p2)
                _dbg.append((ci, round(q_next, 3)))
                if q_next > best_q:
                    best_q = q_next
                    best_act = ci
            except Exception as _ex:
                if getattr(self, '_dbg_on', False):
                    print(f"    EXC ci={ci} {type(_ex).__name__}: {str(_ex)[:60]}", flush=True)
            except Exception:
                continue
        # 执行 best_act
        if getattr(self, '_dbg_on', False):
            print(f"  DBG nhand={_dbg_nhand} ncand={_dbg_ncand} best_q0={best_q0:.3f} "
                  f"acts={_dbg} best_act={best_act}", flush=True)
        if best_act == 24:
            return False
        chosen = hand_sorted[best_act]
        card = Card(chosen.get('name'), chosen.get('suit') or 'spade',
                    chosen.get('number') or 1)
        if card.cardtype == 'equip':
            return self.base._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return self.base._use_phased(game, p, card, [p])
        tgts = []
        for qq in game.alive_players():
            if qq is p:
                continue
            try:
                ok, _ = game.can_use(p, card, [qq], as_card=card)
            except Exception:
                ok = False
            if ok:
                tgts.append(qq)
                break
        if not tgts:
            return False
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return False
        try:
            game.use_card(p, phys, [tgts[0]])
            return True
        except Exception:
            return False


def play_landlord(game, strat_a, strat_b, tok, vocab, dev='cpu', tau=0.0):
    from src.train.sg2_train import DQNAgent, IdentityStrat
    from engine.ai import RuleAI
    from src.train.sg2_train import ReplayBuffer
    g = copy.deepcopy(game)
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    buf = ReplayBuffer(8)
    agent = DQNAgent(strat_a.qnet, tok, vocab, buf, dev, tau=tau)
    agent.opp = base
    g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False))
    except Exception:
        return 0.0, 0, False


def play_landlord_b(game, strat_b, tok, vocab, rng_src, dev='cpu', tau=0.0):
    from src.train.sg2_train import IdentityStrat, ReplayBuffer
    from engine.ai import RuleAI
    g = copy.deepcopy(game)
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    agent = strat_b   # LookaheadAgent（自带 base 引用）
    agent.base = base
    agent.rng = random.Random(rng_src.randrange(10**9))
    g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False))
    except Exception:
        return 0.0, 0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--n-beam', type=int, default=6)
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
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()

    class Carrier:
        def __init__(self, q):
            self.qnet = q
    strat_a = Carrier(qnet)

    diffs = []
    stalls_a = stalls_b = 0
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        w_a, ra, sa = play_landlord(g0, strat_a, None, tok, vocab)
        # B: lookahead agent（每局新建，避免跨局状态）
        strat_b = LookaheadAgent(qnet, tok, vocab, RuleAI(rng=random.Random(1)), rng, n_beam=args.n_beam)
        w_b, rb, sb = play_landlord_b(g0, strat_b, tok, vocab, rng)
        diffs.append(w_b - w_a)
        stalls_a += int(sa)
        stalls_b += int(sb)

    n = len(diffs)
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ci_lo, ci_hi = md - 1.96 * se, md + 1.96 * se
    wa = 100 * sum(1 for d in diffs if d < 0) / max(1, n)
    wb = 100 * sum(1 for d in diffs if d > 0) / max(1, n)
    print(f"===== 1-ply lookahead 对照（{n} 对，argmax）=====")
    print(f"diff = w(lookahead) - w(base) = {md:+.3f} | 95%CI [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"绝对胜率: base {wa:.1f}% | lookahead {wb:.1f}%")
    print(f"stall: A {stalls_a} ({100*stalls_a/max(1,n):.0f}%) | B {stalls_b} ({100*stalls_b/max(1,n):.0f}%)")
    if ci_lo > 0.03:
        print("→ lookahead > +3pt 且 CI 不含 0 → 走 search，响应阶段不必做")
    elif ci_hi < -0.03:
        print("→ lookahead 反而更差 → 查 Q 模拟是否引入噪声")
    else:
        print("→ 平淡（在 ±3pt 内或 CI 含 0）→ v6 是动作空间顶点或 lookahead 收益有限")


if __name__ == '__main__':
    main()