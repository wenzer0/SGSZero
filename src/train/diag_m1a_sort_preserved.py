# -*- coding: utf-8 -*-
"""M1b R2 前诊断（30 分钟，不训练）：固定 200 个弃牌状态，
比较 ep0(warmstart 头) 与 ep7000(RL 后) 的 m1a_head 逐槽输出。

测两件事（都比 Jaccard 更贴近 -3.8pt 代价来源）：
① Spearman ρ(q 逐槽排序 vs 规则 _card_value 排序) —— 热身建立的「哪张该弃」排序是否被洗掉
② 被弃集合（模型 top-num）的规则 _card_value 总和 vs 规则弃集合价值总和 —— 代价直接量

判据（用户定）：
  ρ 明显下降           → 坐实结构问题（mean() 把排序洗掉）→ 改 q_sa 形式
  ρ 稳、价值差变差     → 信号没传到 → 考虑稠密 reward
  ρ 稳、价值差也稳     → -3.8pt 来自别的环节 → 回查 B 臂口径

用法: python src/train/diag_m1a_sort_preserved.py --games 200
"""
import argparse, copy, os, random, statistics, sys, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_qnet(ckpt_path, vocab, m1a_extra=None, dev='cpu'):
    from src.train.sg2_train import QNet
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(ckpt_path, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    if m1a_extra:
        ex = torch.load(m1a_extra, map_location='cpu')
        sd = qnet.state_dict()
        for k, v in ex.items():
            if k in sd and v.shape == sd[k].shape:
                sd[k].copy_(v)
    qnet.eval()
    return qnet


def spearman_rho(x, y):
    """手写 Spearman（ties 取平均秩），x/y 等长 list。"""
    def ranks(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    d1 = (sum((a - mx) ** 2 for a in rx) ** 0.5)
    d2 = (sum((b - my) ** 2 for b in ry) ** 0.5)
    return num / (d1 * d2) if d1 and d2 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--max-states', type=int, default=200)
    ap.add_argument('--ckpt-v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--head-orig', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    ap.add_argument('--head-rl', default=os.path.join(ROOT, 'data_rl', 'sg2_m1b_r1', 'dqn_ep7000.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc, DECISION)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = 'cpu'
    q_orig = load_qnet(args.ckpt_v6, vocab, args.head_orig, dev)
    q_rl = load_qnet(args.head_rl, vocab, None, dev)

    # ① 收集固定弃牌状态：规则弃牌 rollout（避免头参与污染状态分布）
    states = []   # (t, m, cand_pos24, n_h, num, 规则价值列表 per 槽, 规则弃集合价值)
    for gi in range(args.games):
        rng = random.Random(20000 + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(q_orig, tok, vocab, ReplayBuffer(8), dev, tau=0.0, n_step=3)
        agent.opp = base
        agent.m1a_on = False          # 规则弃牌：状态分布 = 规则分布
        agent.m1a_respond_on = False
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        g.recorder = None
        from types import SimpleNamespace
        def val_of(c):
            nm = c.name if not isinstance(c, dict) else c.get('name')
            return base._card_value(SimpleNamespace(name=nm))
        orig_cd = base.choose_discard
        def cd(game, p, num, area='h', prompt=''):
            cards = p.getPosCards(area)
            v0 = [val_of(c) for c in cards]          # 原序价值（规则弃牌用：按价值升序取 num）
            rec = _snapshot(game, p)
            st = rec['state']
            hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                            str(c.get('suit') or ''),
                                                            str(c.get('name'))))
            e = _enc(rec, tok, vocab, dev)
            if e is not None:
                t, m, hp = e
                hp_abs = hp[0]
                n_h = min(len(hand_sorted), int((hp_abs >= 0).sum()))
                if n_h >= 2:
                    hp24 = torch.full((1, 24), -1, dtype=torch.long)
                    hp24[0, :n_h] = hp_abs[:n_h]
                    # 排序序（tokenizer 同序）价值列表：与 hp24 槽位对齐
                    vs_ord = [val_of(h) for h in hand_sorted[:n_h]]
                    rule_pick_val = sum(v0[idx] for idx in sorted(
                        range(len(cards)), key=lambda i: v0[i])[:num])
                    states.append((t, m, hp24, n_h, int(num), vs_ord,
                                   rule_pick_val))
            return orig_cd(game, p, num, area, prompt)
        base.choose_discard = cd
        g.strat = IdentityStrat(agent, base)
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        if len(states) >= args.max_states:
            break
    random.shuffle(states)
    states = states[:args.max_states]
    print(f"固定弃牌状态 {len(states)}", flush=True)

    # ② 双头逐槽输出对比
    rows_orig, rows_rl = [], []
    for t, m, hp24, n_h, num, vals, rv in states:
        cm = (hp24 >= 0).long()
        dt = torch.tensor([DECISION['discard']])
        for tag, qnet in (('orig', q_orig), ('rl', q_rl)):
            with torch.no_grad():
                q = qnet(t, m, hp24, cm, decision_type=dt)[0][:n_h].tolist()
            rho = spearman_rho(q, vals)          # 模型 q 排序 vs 规则价值排序
            pick = sorted(range(n_h), key=lambda i: q[i], reverse=True)[:num]
            mv = sum(vals[i] for i in pick)      # 被弃集合价值（低=好）
            rows_orig.append((rho, mv)) if tag == 'orig' else rows_rl.append((rho, mv))

    def agg(rows):
        n = len(rows)
        rho = statistics.mean(r[0] for r in rows)
        mv = statistics.mean(r[1] for r in rows)
        return n, rho, mv
    no, ro, mo = agg(rows_orig)
    nr, rr, mr = agg(rows_rl)
    # 规则弃集合平均价值（参照）：states 里 rv 已存
    rv_mean = statistics.mean(s[6] for s in states)
    print(f"===== M1a 排序保持诊断（{len(states)} 固定状态，规则弃牌分布）=====")
    print(f"[ep0    ] ρ(q vs 规则价值) = {ro:.4f} | 模型弃集合价值均值 = {mo:.2f}")
    print(f"[ep7000 ] ρ(q vs 规则价值) = {rr:.4f} | 模型弃集合价值均值 = {mr:.2f}")
    print(f"[参照   ] 规则弃集合价值均值 = {rv_mean:.2f}（模型越接近越好）")
    # ρ 为负：q 高=该弃=低价值，与规则价值负相关是对的 → 看 |ρ| 衰减
    d_absrho = abs(ro) - abs(rr)
    d_val = mr - mo
    print(f"|ρ| 衰减 = {d_absrho:+.4f}（ep0 {abs(ro):.3f} → ep7000 {abs(rr):.3f}）"
          f" | Δ模型弃集合价值 = {d_val:+.2f}（+ = 弃了更高价牌，更差）")
    if d_absrho >= 0.10 or d_val >= 0.30:
        verdict = "坐实结构问题：热身排序被洗掉（|ρ|↓ 或 弃更高价牌）→ 改 q_sa 形式（对比/BCE 锚）+ 稠密项"
    elif d_val >= 0.15:
        verdict = "ρ 稳但价值差变差 → 信号没传到 → 考虑稠密 reward"
    else:
        verdict = "ρ 稳、价值差稳 → -3.8pt 来自别处 → 回查 B 臂口径"
    print("→ " + verdict)


if __name__ == '__main__':
    main()
