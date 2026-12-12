# -*- coding: utf-8 -*-
"""M1-1 三臂效应测（2026-11-08 用户，零训练纯推理，同牌 600 对）。

A = 三接口全规则
B = 接 m1_init.pt 的三新头（零初始化起点）
C = 接 m1_final.pt 的三新头（lr=1e-3 训练后）
同牌 seed0=0 / argmax / ε=0。

必报：分接口生效计数(>0)、各臂 decline 率、
      B−A / C−A / C−B 的配对 diff + CI
★ C−B 最值钱：同评估路径下参数与行为都变了、胜负差怎么变
硬验收：A/A 100%、A 臂复现 47.5%、生效计数 >0

判据：
  C−B 明显为正 或 C−A 从 −3.3 收窄到 ≥−1pt → b 第三项成立 → 才批加代/多 seed
  C−B ≈0 且 C−A ≈−3pt → 行为变胜负没动 → 轮到跨 seed 复现
  C−B 显著为负 → 变化方向错 → 回查信号/loss 方向
  C−A 与 −3.3 连小数一样 → harness 没接上/权重没加载（实现问题）

用法: python src/train/diag_m1_three_arm.py --pairs 600
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def build_strat(agent, base, mode):
    """mode: 'rule' = 三接口全走规则 / 'head' = 三接口走 agent 新头"""
    from src.train.sg2_train import IdentityStrat

    class EvalStrat(IdentityStrat):
        def use_phase_action(self, game, p):
            if p.identity == 'zhu':
                return self.agent.use_phase_action(game, p)
            return self.opp.use_phase_action(game, p)

        def save(self, game, savior, dying):
            if mode == 'head' and savior.identity == 'zhu':
                return self.agent.save(game, savior, dying)
            return self.opp.save(game, savior, dying)

        def wuxie(self, game, p, ev):
            if mode == 'head' and p.identity == 'zhu':
                return self.agent.wuxie(game, p, ev)
            return self.opp.wuxie(game, p, ev)

        def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
            if mode == 'head' and picker.identity == 'zhu':
                return self.agent.choose_card_from(game, t, picker, area, prompt, force)
            return self.opp.choose_card_from(game, t, picker, area, prompt, force)

    return EvalStrat(agent, base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=600)
    ap.add_argument('--seed0', type=int, default=0)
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
    from src.train.m1_1_train import M1Agent
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device
    ck = torch.load(args.v6, map_location='cpu')

    def build(sd_path):
        q = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        own = q.state_dict()
        for kk, vv in ck.items():
            if kk in own and vv.shape == own[kk].shape:
                own[kk] = vv
        sd = torch.load(sd_path, map_location='cpu') if sd_path else {}
        for kk, vv in sd.items():
            if kk in own and vv.shape == own[kk].shape:
                own[kk] = vv
        q.load_state_dict(own, strict=False)
        q.eval()
        return q

    # 三臂 qnet
    qA = build(None)              # A：规则（qnet 无关）
    qB = build(args.init)         # B：init 零初始化头
    qC = build(args.final)        # C：final 训练后头

    # 预建牌（同牌 600 对）
    games = []
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        games.append(g0)

    def run(qnet, mode):
        wins = []
        taken = {3: 0, 4: 0, 5: 0}
        decl = {3: 0, 4: 0, 5: 0}
        for g0 in games:
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            base = RuleAI(rng=random.Random(int(b2 * 10**9)))
            agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)
            agent.opp = base
            agent.game = g
            g.strat = build_strat(agent, base, mode)
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception:
                wins.append(0)
            for dt in (3, 4, 5):
                taken[dt] += agent.dt_cnt.get(dt, 0)
                decl[dt] += agent.dt_decline.get(dt, 0)
        return wins, taken, decl

    winsA, _, _ = run(qA, 'rule')
    winsB, takenB, declB = run(qB, 'head')
    winsC, takenC, declC = run(qC, 'head')

    n = len(winsA)
    print(f"===== M1-1 三臂效应测（{n} 对同牌 seed0={args.seed0}，argmax ε=0）=====")
    print(f"生效计数: B(init) {takenB} | C(final) {takenC}")
    rate = lambda d, t: {k: f"{100*d[k]/max(1,t[k]):.0f}%" for k in (3, 4, 5)}
    print(f"decline 率: B {rate(declB, takenB)} | C {rate(declC, takenC)}")

    def pair_diff(xw, yw, xname, yname):
        ds = [y - x for x, y in zip(xw, yw)]
        md = statistics.mean(ds)
        se = statistics.stdev(ds) / math.sqrt(len(ds)) if len(ds) > 1 else 0.0
        print(f"{yname}−{xname} = {100*md:+.1f}pt | CI [{100*(md-1.96*se):+.1f}, "
              f"{100*(md+1.96*se):+.1f}]")
        return md, se

    wa = 100 * sum(winsA) / max(1, n)
    wb = 100 * sum(winsB) / max(1, n)
    wc = 100 * sum(winsC) / max(1, n)
    print(f"绝对胜率: A(规则) {wa:.1f}% | B(init头) {wb:.1f}% | C(final头) {wc:.1f}%")
    pair_diff(winsA, winsB, 'A', 'B')
    pair_diff(winsA, winsC, 'A', 'C')
    md_cb, se_cb = pair_diff(winsB, winsC, 'B', 'C')
    # ③ 逐 pair 差原始分布（B vs C：ds ∈ {-1,0,+1} 计数，坐实/推翻 ≈9% 抵消）
    from collections import Counter
    ds_bc = Counter(c - b for b, c in zip(winsB, winsC))
    tot = max(1, sum(ds_bc.values()))
    print(f"逐 pair 差 C−B 分布: {dict(sorted(ds_bc.items()))} "
          f"(diff≠0 占比 {100*(tot-ds_bc[0])/tot:.1f}%)")
    if ds_bc[1] == ds_bc[-1]:
        print("  → +1 与 −1 精确相等 → 抵消形态坐实（改变局相消，无方向）")
    elif abs(ds_bc[1] - ds_bc[-1]) <= max(2, int(tot * 0.02)):
        print(f"  → +1={ds_bc[1]} vs −1={ds_bc[-1]} 近似相等 → 抵消形态（净和由方向差驱动，很小）")
    else:
        print(f"  → +1={ds_bc[1]} vs −1={ds_bc[-1]} 不平衡 → 非纯抵消（9% 反推作废，按实测重定性）")

    # A/A：B 臂重跑一致性（40 对）
    aa_ok = 0
    for pair in range(min(40, n)):
        g0 = games[pair]
        outs = []
        for _ in range(2):
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            base = RuleAI(rng=random.Random(int(b2 * 10**9)))
            agent = M1Agent(qB, tok, vocab, dev, eps=0.0)
            agent.opp = base
            agent.game = g
            g.strat = build_strat(agent, base, 'head')
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                outs.append((g.winner, g.roundNumber))
            except Exception:
                outs.append(('err', -1))
        aa_ok += int(outs[0] == outs[1])
    print(f"A/A(头路径): {100*aa_ok/min(40,n):.0f}% ({aa_ok}/{min(40,n)})")

    # 判读
    eff = all(takenC[dt] > 0 for dt in (3, 4, 5))
    print("\n判读：")
    if not eff:
        print("→ 生效=0 or 权重未加载 → 实现问题，不算结论")
    elif md_cb - 1.96 * se_cb > 0 or (wc - wa >= -1.0 and wc - wa > -3.3 + 0.5):
        print("→ C−B 明显正 或 C−A 从 −3.3 收窄到 ≥−1pt → b 第三项成立 → 批加代/多 seed")
    elif abs(md_cb) < 0.01 and abs((wc - wa) + 3.3) < 0.5:
        print("→ C−A 与 −3.3 连小数一样 → harness 没接上（实现问题）")
    elif md_cb + 1.96 * se_cb < 0:
        print("→ C−B 显著负 → 变化方向错 → 回查信号/loss 方向，加代与多 seed 不批")
    else:
        print("→ C−B ≈0 且 C−A ≈−3pt → 行为变胜负没动 → 轮到跨 seed 复现")


if __name__ == '__main__':
    main()