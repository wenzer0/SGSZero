# -*- coding: utf-8 -*-
"""M3 端到端 profile（2026-11-08 用户）：采样/前向/训练步/评估 四项分时。

复用 m1_1_train 的整代循环，在外围对四段计时（不改训练逻辑）。
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import argparse
import random
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-per-gen', type=int, default=200)
    ap.add_argument('--eval-pairs', type=int, default=150)  # profile 用 150 对省时
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, DECISION, IdentityStrat
    from src.train.m1_1_train import M1Agent
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device

    torch.manual_seed(777)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'), map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    # 三件必配复现：m1a_head 末层零初始化（对齐 lr=1e-3 波长测）
    for m in qnet.m1a_head.modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == 1:
            m.weight.data.zero_(); m.bias.data.zero_()
    qnet.load_state_dict(own, strict=False)
    frozen = 0
    for name, p in qnet.named_parameters():
        if not (name.startswith('dt_emb') or name.startswith('m1a_head')):
            p.requires_grad = False
            frozen += 1
    dt_mask = torch.zeros_like(qnet.dt_emb.weight)
    dt_mask[3] = dt_mask[4] = dt_mask[5] = 1.0
    qnet.dt_emb.weight.register_hook(lambda g: g * dt_mask)
    opt = torch.optim.Adam([p for p in qnet.parameters() if p.requires_grad], lr=1e-3)
    qnet.eval()

    # ---- 计时 ----
    t_sample = t_train = 0.0
    n_games = 0
    dec_steps = 0
    t0 = time.time()
    zs, game_logs = [], []
    for gi in range(args.games_per_gen):
        rng = random.Random(0 * 100000 + 0 * 10000 + gi)
        base = RuleAI(rng=rng)
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.05)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        class M1S(IdentityStrat):
            def use_phase_action(self, game, p):
                if p.identity == 'zhu': return agent.use_phase_action(game, p)
                return base.use_phase_action(game, p)
            def save(self, game, savior, dying):
                if savior.identity == 'zhu': return agent.save(game, savior, dying)
                return base.save(game, savior, dying)
            def wuxie(self, game, p, ev):
                if p.identity == 'zhu': return agent.wuxie(game, p, ev)
                return base.wuxie(game, p, ev)
            def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                if picker.identity == 'zhu': return agent.choose_card_from(game, t, picker, area, prompt, force)
                return base.choose_card_from(game, t, picker, area, prompt, force)
        g.strat = M1S(agent, base)
        g.recorder = None
        ts = time.time()
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        t_sample += time.time() - ts
        z = 1.0 if res['winner'] == 'zhu' else -1.0
        zs.append(z)
        if agent.step_logs:
            game_logs.append((agent.step_logs, z))
            dec_steps += len(agent.step_logs)
        n_games += 1

    # 训练段（C 自适应 + 逐样本 opt.step，近似主循环）
    zb = torch.tensor(zs).float().mean().item() if zs else 0.0
    dt_ce = {3: [], 4: [], 5: []}
    with torch.no_grad():
        for sl, z in game_logs:
            for t, m, cp, cm, chosen, dt_ in sl:
                if (z - zb) > 0 and dt_ in dt_ce:
                    qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                              decision_type=torch.tensor([dt_]).to(dev))[0]
                    dt_ce[dt_].append(torch.nn.functional.cross_entropy(
                        qq.unsqueeze(0), torch.tensor([chosen], device=dev)).item())
    c_scale = {dt: (torch.median(torch.tensor(v)).item() if v else 1.0)
               for dt, v in dt_ce.items()}
    tt = time.time()
    for sl, z in game_logs:
        for t, m, cp, cm, chosen, dt_ in sl:
            A = z - zb
            if A == 0 or dt_ not in (3, 4, 5):
                continue
            qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                      decision_type=torch.tensor([dt_]).to(dev))[0]
            ce = torch.nn.functional.cross_entropy(qq.unsqueeze(0),
                                                   torch.tensor([chosen], device=dev))
            l = ce if A > 0 else torch.clamp(c_scale[dt_] - ce, min=0.0, max=c_scale[dt_])
            opt.zero_grad()
            (abs(A) * l).backward()
            opt.step()
    t_train = time.time() - tt

    # 评估段
    from src.train.m2_min import eval_vs_rule
    te = time.time()
    wr = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, 0, dev, os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    t_eval = time.time() - te

    t_total = time.time() - t0
    print(f"===== M3 端到端 profile（{n_games} 局，{dec_steps} 决策步，dev={dev}）=====")
    print(f"采样(局rollout包括决策前向): {t_sample:.1f}s ({100*t_sample/t_total:.0f}%)")
    print(f"训练(C计算+逐样本opt.step):  {t_train:.1f}s ({100*t_train/t_total:.0f}%)")
    print(f"评估({args.eval_pairs}对):     {t_eval:.1f}s ({100*t_eval/t_total:.0f}%)")
    print(f"合计: {t_total:.1f}s → 端到端 {n_games/t_total:.2f} 局/秒 "
          f"(10万局 {100000/(n_games/t_total)/3600:.1f}h)")
    print(f"决策步/局 {dec_steps/max(1,n_games):.1f} → 训练步/局 {dec_steps/max(1,n_games):.1f}")
    print("物理判据: 端到端 ≥2 局/秒 ⇒ 10万局 ≤14h")

if __name__ == '__main__':
    main()
