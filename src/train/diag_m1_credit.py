# -*- coding: utf-8 -*-
"""M1-1 信用分配诊断（2026-11-08 用户四件，零训练纯推理）。

用 m1_final 纯推理采集 N 局 rollout（每局 step_logs + z，无 opt.step），按 dt 分列：
① 赢局(z=+1) vs 输局(z=-1) 各 dt 的 decline 率 / 所选槽分布
② 同 dt 内所选动作 CE 在赢/输局的可分性（均值差 + CI + AUC）
③ 逐 pair 差原始分布（三臂已坐实 {-1:27,0:546,1:27} 精确抵消）
④ 每代独立胜负比特数 vs 可训参数/状态数量级

判据：
  赢/输动作分布无差异 + AUC≈0.5 → 回报结构无方向
    → M3 前置必须先改回报（分锚/动作级优势），非加局数/加算力
  有差异但训练没利用 → 回查 C 自适应 clamp 饱和率（不换 loss）
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=150)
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
    sd = torch.load(args.ckpt, map_location='cpu')
    for k, v in sd.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own, strict=False)
    qnet.eval()

    # 采集 rollout（纯推理、无更新）
    samples = []   # (step_logs, z)
    for gi in range(args.games):
        rng = random.Random(95000 + gi)
        base = RuleAI(rng=rng)
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        from src.train.sg2_train import IdentityStrat
        class M1S(IdentityStrat):
            def use_phase_action(self, game, p):
                if p.identity == 'zhu':
                    return self.agent.use_phase_action(game, p)
                return self.opp.use_phase_action(game, p)
            def save(self, game, savior, dying):
                if savior.identity == 'zhu':
                    return self.agent.save(game, savior, dying)
                return self.opp.save(game, savior, dying)
            def wuxie(self, game, p, ev):
                if p.identity == 'zhu':
                    return self.agent.wuxie(game, p, ev)
                return self.opp.wuxie(game, p, ev)
            def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                if picker.identity == 'zhu':
                    return self.agent.choose_card_from(game, t, picker, area, prompt, force)
                return self.opp.choose_card_from(game, t, picker, area, prompt, force)
        g.strat = M1S(agent, base)
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        z = 1.0 if res['winner'] == 'zhu' else -1.0
        if agent.step_logs:
            samples.append((list(agent.step_logs), z))
        agent.step_logs = []
    n_games = len(samples)
    print(f"===== M1-1 信用分配诊断（{n_games} 局 rollout，m1_final 纯推理）=====")

    # ④ 信息量账（先报，简单）
    n_param = (sum(p.numel() for p in qnet.dt_emb.parameters()) +
               sum(p.numel() for p in qnet.m1a_head.parameters()))
    print(f"④ 胜负比特数 = {n_games}（每局 1 bit z）| 可训参数 = {n_param} "
          f"| 决策步/局 ≈ {sum(len(s) for s, _ in samples)/max(1,n_games):.1f}")
    print(f"   信息量: {n_games} bit vs {n_param} 参数 → 先验严重欠定（{n_param//max(1,n_games)} 参数/bit）")

    # ① 赢/输局各 dt 分布
    print("① 赢局(z+1) vs 输局(z-1)，各 dt decline 率 / 样本数:")
    for dt, nm in ((3, 'save'), (4, 'wuxie'), (5, 'card_from')):
        win_decl, win_n = 0, 0
        lose_decl, lose_n = 0, 0
        for sl, z in samples:
            for t, m, cp, cm, ch, d in sl:
                if d != dt:
                    continue
                is_decl = int(ch == cp.size(1) - 1)
                if z > 0:
                    win_n += 1
                    win_decl += is_decl
                else:
                    lose_n += 1
                    lose_decl += is_decl
        rw = 100 * win_decl / max(1, win_n)
        rl = 100 * lose_decl / max(1, lose_n)
        print(f"   {nm:<11} 赢 decl {rw:.0f}% ({win_n} 样本) | 输 decl {rl:.0f}% ({lose_n}) "
              f"| 差 {rw-rl:+.1f}pt {'← 无差异' if abs(rw-rl) < 10 else ''}")

    # ② 同 dt 内所选动作 CE 在赢/输局可分性
    print("② 同 dt 内 selected 动作 CE 赢 vs 输（均值差+96%CI + AUC）:")
    for dt, nm in ((3, 'save'), (4, 'wuxie'), (5, 'card_from')):
        ce_w, ce_l, n_w, n_l = [], [], 0, 0
        with torch.no_grad():
            for sl, z in samples:
                for t, m, cp, cm, ch, d in sl:
                    if d != dt:
                        continue
                    qv = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                              decision_type=torch.tensor([dt]).to(dev))[0]
                    ce_v = torch.nn.functional.cross_entropy(
                        qv.unsqueeze(0), torch.tensor([ch], device=dev)).item()
                    if z > 0:
                        ce_w.append(ce_v); n_w += 1
                    else:
                        ce_l.append(ce_v); n_l += 1
        if len(ce_w) >= 5 and len(ce_l) >= 5:
            mw, ml = statistics.mean(ce_w), statistics.mean(ce_l)
            se = math.sqrt(statistics.variance(ce_w)/len(ce_w) +
                           statistics.variance(ce_l)/len(ce_l))
            # AUC：P(赢局 CE < 随机输局 CE) 近似（小样本用简单 rank 比）
            auc = 0.0; cmp_n = 0
            for a in ce_w:
                for b in ce_l:
                    auc += int(a < b) + 0.5 * int(a == b)
                    cmp_n += 1
            auc /= max(1, cmp_n)
            d12 = (mw - ml)
            print(f"   {nm:<11} CE: 赢 {mw:.3f} vs 输 {ml:.3f} | 差 {d12:+.3f} "
                  f"CI [{d12-1.96*se:+.3f},{d12+1.96*se:+.3f}] | AUC {auc:.3f} "
                  f"({'≈0.5 无方向' if abs(auc-0.5) < 0.08 else '有方向!'})")
        else:
            print(f"   {nm:<11} 赢 {n_w}/输 {n_l} 样本不足")

    # 综合
    print("判读：")
    print("  （逐 pair 差已坐实 {-1:27,0:546,1:27} 精确抵消 → 训练影响胜负但无方向）")
    print("  → 若各 dt 赢/输分布无差异且 AUC≈0.5 → 回报结构无方向 → M3 前置先改回报")


if __name__ == '__main__':
    main()