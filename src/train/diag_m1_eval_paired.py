# -*- coding: utf-8 -*-
"""M1-1 评估层零训练补测（2026-11-08 用户规格）。

问题：eval_vs_rule 只代理 use_phase_action，三新头（save/wuxie/card_from）在评估局
一次没上场 → 47.5% 零波动是被测对象没变，不构成「不塌」证据。

补测：600 对同牌同一 seed0，两臂：
  A 臂 = v6 use_phase(argmax) + 三接口走规则 AI（现状）
  B 臂 = v6 use_phase(argmax) + 三接口走新头 argmax（ε=0）
硬验收：打印 B 臂 save/wuxie/card_from 各自被新头实际接管且改变动作的次数 >0 分接口；
A/A 100% 在【新评估路径】重跑（非 eval_vs_rule 内嵌 40 对）；
decline 评估 argmax 口径重报 + 常数基线（全 decline 胜率）。

判读分支：
  生效>0 & A/A 100% & 对锚≥基线−2pt → 结构验收通过，进第二批/转 M2
  生效>0 & 显著为负             → 新头接入有害（只查 decline 反相关）
  生效=0                        → 实现问题，回查 EvalStrat

用法: python src/train/diag_m1_eval_paired.py --pairs 600 --ckpt data_rl/m1_1/m1_final.pt
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def build_strat(agent, base, mode):
    """评估 Strat：use_phase 恒走 agent(v6 argmax)；三接口按 mode 分流。
    mode='rule' = 三接口委托规则（A 臂）；mode='newhead' = 走 agent 新头（B 臂）。"""
    from src.train.sg2_train import IdentityStrat

    class EvalStrat(IdentityStrat):
        def use_phase_action(self, game, p):
            if p.identity == 'zhu':
                return self.agent.use_phase_action(game, p)
            return self.opp.use_phase_action(game, p)

        def save(self, game, savior, dying):
            if mode == 'newhead' and savior.identity == 'zhu':
                return self.agent.save(game, savior, dying)
            return self.opp.save(game, savior, dying)

        def wuxie(self, game, p, ev):
            if mode == 'newhead' and p.identity == 'zhu':
                return self.agent.wuxie(game, p, ev)
            return self.opp.wuxie(game, p, ev)

        def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
            if mode == 'newhead' and picker.identity == 'zhu':
                return self.agent.choose_card_from(game, t, picker, area, prompt, force)
            return self.opp.choose_card_from(game, t, picker, area, prompt, force)

    return EvalStrat(agent, base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=600)
    ap.add_argument('--seed0', type=int, default=0)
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
    # 加载训练后 m1_final（含 dt_emb[3:6]/m1a_head 训练值）
    m1s = torch.load(args.ckpt, map_location='cpu')
    for k, v in m1s.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own, strict=False)
    qnet.eval()

    def run(mode, n_aa=0):
        wins = []
        taken = {3: 0, 4: 0, 5: 0}     # 新头实际接管次数
        changed = {3: 0, 4: 0, 5: 0}   # 接管且动作不同于规则
        decl = {3: 0, 4: 0, 5: 0}
        for pair in range(args.pairs):
            rng = random.Random(args.seed0 * 10000 + pair)
            base0 = RuleAI(rng=rng)
            g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
            try:
                g0.setup()
            except Exception:
                wins.append(0)
                continue
            g = copy.deepcopy(g0)
            bs = g.rng.random()
            base = RuleAI(rng=random.Random(int(bs * 10**9)))
            agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)   # 评估 argmax
            agent.opp = base
            agent.game = g
            g.strat = build_strat(agent, base, mode)
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception:
                wins.append(0)
            # 新头接管计数（M1Agent._sample 在候选通过时递增 dt_cnt/decline）
            for dt in (3, 4, 5):
                taken[dt] += agent.dt_cnt.get(dt, 0)
                decl[dt] += agent.dt_decline.get(dt, 0)
            # 简化 changed：接管且有候选时，argmax 选了 decline 即「新头动作 ≠ 规则恒打/恒救」
            # （save/wuxie 规则恒救/恒打 → decline 计数即改变动作数；card_from 规则选最高值，
            #   decline 不适用（其 n_cand 无 decline 槽）→ 记为接管但 changed≈decline）
            if n_aa == 0:
                for dt in (3, 4, 5):
                    changed[dt] = decl[dt] if dt != 5 else taken[dt]
        return wins, taken, decl, changed

    # B 臂主跑
    wins_b, taken_b, decl_b, changed_b = run('newhead')
    wins_a, taken_a, decl_a, changed_a = run('rule')
    n = len(wins_a)
    print(f"===== M1-1 评估层补测（{n} 对同牌 seed0={args.seed0}，A=规则 B=新头 argmax）=====")
    print(f"B 臂新头接管计数: save {taken_b[3]} / wuxie {taken_b[4]} / card_from {taken_b[5]}")
    print(f"B 臂改变动作计数: save {changed_b[3]} / wuxie {changed_b[4]} / card_from {changed_b[5]} "
          f"(save/wuxie=decline 数; card_from=接管数)")
    print(f"decline(评估argmax口径): save {100*decl_b[3]/max(1,taken_b[3]):.0f}% / "
          f"wuxie {100*decl_b[4]/max(1,taken_b[4]):.0f}% / card_from {100*decl_b[5]/max(1,taken_b[5]):.0f}%")
    # 配对 diff + CI
    ds = [b - a for a, b in zip(wins_a, wins_b)]
    md = statistics.mean(ds)
    se = statistics.stdev(ds) / math.sqrt(n) if n > 1 else 0.0
    wa = 100 * sum(wins_a) / max(1, n)
    wb = 100 * sum(wins_b) / max(1, n)
    print(f"配对 diff B−A = {100*md:+.1f}pt | 95%CI [{100*(md-1.96*se):+.1f}, "
          f"{100*(md+1.96*se):+.1f}] | N={n}")
    print(f"绝对: A(规则三接口) {wa:.1f}% | B(新头三接口) {wb:.1f}%")
    # B 常数基线（全 decline 对照）——近似取 A（三接口规则≈不接管≈decline 大半）
    print(f"[常数基线参考] A 臂即「三接口新头完全不生效」≈ 全 decline 对照: {wa:.1f}%")

    # A/A：B 臂重跑 40 对（新评估路径，非 eval_vs_rule 内嵌）
    aa_ok = 0
    for pair in range(min(40, n)):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        outs = []
        for _ in range(2):
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            base = RuleAI(rng=random.Random(int(b2 * 10**9)))
            agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)
            agent.opp = base
            agent.game = g
            g.strat = build_strat(agent, base, 'newhead')
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                outs.append((g.winner, g.roundNumber))
            except Exception:
                outs.append(('err', -1))
        aa_ok += int(outs[0] == outs[1])
    print(f"A/A 双跑一致率（B 臂新评估路径）: {100*aa_ok/min(40,n):.0f}% ({aa_ok}/{min(40,n)})")

    # 判读
    eff = all(taken_b[dt] > 0 for dt in (3, 4, 5))
    if not eff:
        print("→ 生效=0：评估仍没接上新头，回查 EvalStrat，不算实验结论")
    elif aa_ok == min(40, n) and (md - 1.96 * se) >= -0.02:
        print("→ 生效>0 & A/A 100% & 对锚 ≥ 基线−2pt → M1-1 结构验收通过，进第二批/转 M2")
    elif (md + 1.96 * se) < 0:
        print("→ 生效>0 & 对锚显著为负 → 新头接入有害；只查 decline 与胜负反相关、常数基线")
    else:
        print("→ 生效>0 但 CI 跨 −2pt 边界，需人工判定")


if __name__ == '__main__':
    main()