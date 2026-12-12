# -*- coding: utf-8 -*-
"""M1b B 臂基线：warm start discard 头（未 RL）vs 规则弃牌（600 对配对）。

A 臂 = v6 规则弃牌（m1a_on off，discard 走规则）
B 臂 = M1a warm start discard 头（m1a_on on + m1a_respond_on off，单变量）
respond 两臂都走规则。tau=0（评估 argmax）。报 discard 触发次数。
判据（非劣护栏）：点估计>=0 且 CI 下界>=-2pt 且 N>=600。
用途：C(RL后) - B 的差才是 RL 净增益；没有 B，C vs A 归因不清。
"""
import argparse, copy, math, os, random, statistics, sys, torch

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


def play_landlord(game, tok, vocab, buf, qnet, use_head):
    from src.train.sg2_train import DQNAgent, IdentityStrat
    from engine.ai import RuleAI
    g = copy.deepcopy(game)
    base_seed = g.rng.random()
    base = RuleAI(rng=random.Random(int(base_seed * 10**9)))
    agent = DQNAgent(qnet, tok, vocab, buf, 'cpu', tau=0.0)
    agent.opp = base
    agent.game = g
    agent.m1a_on = use_head
    agent.m1a_respond_on = False   # respond 一律规则
    agent.discard_count = 0
    g.strat = IdentityStrat(agent, base)
    g.recorder = None
    try:
        g.phaseLoop(start=g.zhu, max_rounds=100)
        w = 1.0 if g.winner == 'zhu' else 0.0
        return w, g.roundNumber, bool(getattr(g, 'stall', False)), agent.discard_count
    except Exception:
        return 0.0, 0, False, agent.discard_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=600)
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--m1a-extra', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    ap.add_argument('--c-ckpt', default=None,
                    help='C 臂（M1b RL 后）ckpt：与 A 规则臂配对。不给则只测 B-A。')
    ap.add_argument('--c-extra', default=None,
                    help='C 臂附加权重（若 c-ckpt 是增量形式）')
    ap.add_argument('--seed0', type=int, default=0)
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import ReplayBuffer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    qnet = load_qnet(args.ckpt, vocab, args.m1a_extra, 'cpu')
    qnet_c = load_qnet(args.c_ckpt, vocab, args.c_extra, 'cpu') if args.c_ckpt else None
    buf_a, buf_b = ReplayBuffer(8), ReplayBuffer(8)
    buf_c = ReplayBuffer(8)

    diffs, diffs_c, diffs_cb = [], [], []
    stall_a = stall_b = stall_c = 0
    trig_a = trig_b = trig_c = 0
    win_a = win_b = win_c = 0
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        w_a, ra, sa, ta = play_landlord(g0, tok, vocab, buf_a, qnet, use_head=False)
        w_b, rb, sb, tb = play_landlord(g0, tok, vocab, buf_b, qnet, use_head=True)
        diffs.append(w_b - w_a)
        win_a += int(w_a >= 0.5); win_b += int(w_b >= 0.5)
        stall_a += int(sa); stall_b += int(sb)
        trig_a += ta; trig_b += tb
        if qnet_c is not None:
            w_c, rc, sc, tc = play_landlord(g0, tok, vocab, buf_c, qnet_c, use_head=True)
            diffs_c.append(w_c - w_a)
            diffs_cb.append(w_c - w_b)   # C-B 直接配对差（同 seed）
            win_c += int(w_c >= 0.5)
            stall_c += int(sc); trig_c += tc

    n = len(diffs)
    md = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    ci_lo, ci_hi = md - 1.96 * se, md + 1.96 * se
    wa = 100 * win_a / max(1, n)
    wb = 100 * win_b / max(1, n)
    print(f"===== M1b 三臂配对（{n} 对）=====")
    print(f"[B-A] 起点坑 w(warmstart)-w(规则) = {md:+.3f} | 95%CI [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"      绝对胜率: A(规则) {wa:.1f}% | B(warmstart) {wb:.1f}%")
    print(f"      discard 触发: A {trig_a} ({trig_a/max(1,n):.1f}/局) | B {trig_b} ({trig_b/max(1,n):.1f}/局)")
    if qnet_c is not None:
        nc = len(diffs_c)
        mdc = statistics.mean(diffs_c)
        sdc = statistics.stdev(diffs_c) if nc > 1 else 0.0
        sec = sdc / math.sqrt(nc)
        cilo_c, cihi_c = mdc - 1.96 * sec, mdc + 1.96 * sec
        wc = 100 * win_c / max(1, nc)
        # C-B = (C-A) - (B-A)：同 seed 配对，两段各自独立同分布 → 差可加
        mdb = md
        print(f"[C-A] 相对规则 w(C RL)-w(规则) = {mdc:+.3f} | 95%CI [{cilo_c:+.3f}, {cihi_c:+.3f}]")
        print(f"      绝对胜率: C(RL) {wc:.1f}%（A {wa:.1f}% 同批）")
        ncb = len(diffs_cb)
        mdcb = statistics.mean(diffs_cb)
        sdcb = statistics.stdev(diffs_cb) if ncb > 1 else 0.0
        secb = sdcb / math.sqrt(ncb)
        cilo_cb, cihi_cb = mdcb - 1.96 * secb, mdcb + 1.96 * secb
        print(f"[C-B] RL 净赚（直接配对） = {mdcb:+.3f} | 95%CI [{cilo_cb:+.3f}, {cihi_cb:+.3f}] | N={ncb}")
        print(f"      stall: A {stall_a} | B {stall_b} | C {stall_c}")
        okc = mdc >= 0 and cilo_c >= -0.02 and nc >= 600
        print("→ C-A " + ("✅ 非劣护栏过（未弄坏系统）" if okc else "❌ C-A 非劣失败，回查 RL"))
        cb_sig = cilo_cb > 0

    else:
        ok = md >= 0 and ci_lo >= -0.02 and n >= 600
        print("→ " + ("✅ 非劣：warm start 头未把系统弄坏，B 臂可用作归因基准"
                      if ok else "❌ 非劣失败：warm start 头拖累，回查 rollout/头"))


if __name__ == '__main__':
    main()
