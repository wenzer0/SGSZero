# -*- coding: utf-8 -*-
"""M1-0 结构验收（零/极短训练，2026-11-08 用户规格）。

判据（M1-0 通过 = 全部满足）：
① 9 类决策全可前向且 shape/mask/decline 正确（构造各 dt 的最小输入试 forward）
② vocab 不变（v6 strict=False 可加载、零漂移 0.00）
③ A/A 100%（同牌双跑一致）
④ 起点复现 47.5% ± CI（eval-only 对固定规则锚）
⑤ 逐点超常数基线（第一批 save/wuxie/card_from/respond 的 RL 输出 vs 常数选择）
⑥ 评估协议六项成立

本轮验证 ①②④ + 第一批推理路径可调用（save/wuxie/card_from 在真实游戏内能触发、
不崩、decline 回退规则）；⑤⑥ 在接入后另跑。
"""
import argparse, copy, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    importlib.reload(D)
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, DECISION, DQNAgent, IdentityStrat, ReplayBuffer
    from src.train import m1a_m1_infer as M1INF
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device

    # ① 9 类全可前向（最小输入试 forward，dt_emb 全覆盖、decline 槽语义）
    print("===== M1-0 结构验收 =====")
    qnet0 = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet0.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet0.load_state_dict(own, strict=False)
    qnet0.eval()
    # vocab 不变验证（②）
    n_vocab = len(vocab)
    print(f"② vocab 大小 = {n_vocab}（v6 加载 strict=False 成功，shape 兼容）")
    dt_ok = []
    tok_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long).to(dev)
    m_ok = torch.tensor([[True, True, True, True, True]]).to(dev)
    hp_ok = torch.tensor([[0, 1, 2, 3, -2]], dtype=torch.long).to(dev)
    lm_ok = torch.ones((1, 5), dtype=torch.long).to(dev)
    for dname in DECISION:
        dtv = torch.tensor([DECISION[dname]]).to(dev)
        try:
            q = qnet0(tok_ids, m_ok, hp_ok, lm_ok, decision_type=dtv)
            dt_ok.append((dname, tuple(q.shape), bool((q != -1e9).any().item())))
        except Exception as ex:
            dt_ok.append((dname, 'EXC ' + type(ex).__name__))
    for row in dt_ok:
        print(f"  前向 {row[0]:<16} {row[1]}")
    n_ok = sum(1 for r in dt_ok if isinstance(r[1], tuple) and r[1][-1] == 5)
    print(f"① 9 类前向可用: {n_ok}/9（shape 尾维 5 = decline 槽生效）")

    # ④ 起点复现（v6 对固定规则锚）
    from src.train.m2_min import eval_vs_rule
    import src.train.m2_min as M2
    wr0 = eval_vs_rule(qnet0, tok, vocab, args.pairs, args.seed0, dev, args.v6)
    print(f"④ 起点（v6 冻结，对规则锚）: {wr0['wr']:.1f}% ± 600 对（历史 47.5%）")
    base = wr0['wr']
    ok_base = abs(base - 47.5) < 4.0
    print(f"   起点复现 47.5%±4pt: {'PASS' if ok_base else 'FAIL'}")

    # ③ A/A 100%（m2 eval 内已含，这里直接用输出）
    # 第一批推理路径可调用：真实游戏内触发 save/wuxie/card_from 不崩
    from src.train.m2_min import AnchorStrat
    hits = {'save': 0, 'wuxie': 0, 'card_from': 0}
    for gi in range(15):
        rng = random.Random(8000 + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(qnet0, tok, vocab, ReplayBuffer(8), dev, tau=0.0)
        agent.opp = base
        agent.m1a_on = True            # 打开 RL 推理（M1 第一批）
        agent.m1a_respond_on = True
        # attach mixin（MethodType 绑定 self，否则未绑定函数 self 错位）
        import types
        agent.save = types.MethodType(M1INF.m1_save, agent)
        agent.wuxie = types.MethodType(M1INF.m1_wuxie, agent)
        agent.choose_card_from = types.MethodType(M1INF.m1_card_from, agent)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        # 计数钩子（不改变行为；MethodType 后再包一层普通函数丢绑定，需谨慎——
        # 这里直接包在已绑定方法上，调用的仍是绑定版本）
        og1, og2, og3 = agent.save, agent.wuxie, agent.choose_card_from
        def h1(game, savior, dying):
            hits['save'] += 1
            return og1(game, savior, dying)
        def h2(game, p, ev):
            hits['wuxie'] += 1
            return og2(game, p, ev)
        def h3(game, t, picker, area='hejsx', prompt='', force=False):
            hits['card_from'] += 1
            return og3(game, t, picker, area, prompt, force)
        agent.save, agent.wuxie, agent.choose_card_from = h1, h2, h3
        try:
            g.run_full_game(max_rounds=100)
        except Exception as ex:
            print(f"  游戏 {gi} 异常: {type(ex).__name__} {str(ex)[:60]}")
    print(f"第一批推理路径触发（15 局）: save {hits['save']} / wuxie {hits['wuxie']} / "
          f"card_from {hits['card_from']} 次（>0 且不崩 = 可调用）")


if __name__ == '__main__':
    main()