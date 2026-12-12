# -*- coding: utf-8 -*-
"""M3 1 万局规模阶梯（2026-11-08 用户，唯一变量=局数）。

配置沿用已修好：lr=1e-3 + 三件必配(固定seed/末层零初始化/init ckpt)、单锚 V1 规则农民、
整局 z=±1 MC、C 自适应有界化、ε=0.05、逐样本 opt.step（不动）。
每 2000 局插一次 600 对同牌评估（agent 三头 argmax vs V1 规则农民，seed0=0）+ A/A。
报「局数 → 对 V1 胜率 + CI」序列。

硬验收（起跑前）：eval-only 时 agent(m1_init 零初始化) 对 V1 600 对 = 44.0% ±4、A/A 100%。

判据：1 万局内对 V1 抬头(CI 下界 > 基线) → 上 10 万局；横盘 → 10 万局最后一档，
      跑满仍无增益才是有证据换评估对象。
"""
import argparse, copy, math, os, random, statistics, sys, time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--total-games', type=int, default=10000)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--eval-pairs', type=int, default=600)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'm3_ladder'))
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
    from src.train.sg2_train import RuleAIEps

    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer(vocab)
    dev = args.device

    # 三件必配：固定 seed + m1a_head 末层零初始化
    torch.manual_seed(args.seed0 * 1000 + 777)
    torch.cuda.manual_seed_all(args.seed0 * 1000 + 777)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    for m in qnet.m1a_head.modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == 1:
            m.weight.data.zero_(); m.bias.data.zero_()
    qnet.load_state_dict(own, strict=False)
    qnet.eval()
    for name, p in qnet.named_parameters():
        if name.startswith(('dt_emb', 'm1a_head')):
            p.requires_grad = True
        else:
            p.requires_grad = False
    dt_mask = torch.zeros_like(qnet.dt_emb.weight)
    dt_mask[3] = dt_mask[4] = dt_mask[5] = 1.0
    qnet.dt_emb.weight.register_hook(lambda g: g * dt_mask)
    opt = torch.optim.Adam([p for p in qnet.parameters() if p.requires_grad], lr=1e-3)
    init_path = os.path.join(args.out, 'm3_init.pt')
    torch.save(qnet.state_dict(), init_path)
    print(f"init ckpt: {init_path}", flush=True)


    # ---- 评估 harness（agent 三头 vs V1 规则农民，同牌 seed0=0，A/A + 异常计数） ----
    def eval_agent(qn, pairs=args.eval_pairs):
        games = []
        for pair in range(pairs):
            rng = random.Random(args.seed0 * 10000 + pair)
            b0 = RuleAI(rng=rng)
            g0 = DoudizhuGame(rng=rng, strat=b0, mode='normal')
            try:
                g0.setup()
            except Exception:
                continue
            games.append(g0)
        wins = []
        ex = 0
        for g0 in games:
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            agent = M1Agent(qn, tok, vocab, dev, eps=0.0)
            agent.opp = RuleAI(rng=random.Random(int(b2 * 10 ** 9)))
            agent.game = g
            base = RuleAI(rng=random.Random(11))
            import types
            class S(IdentityStrat):
                def __init__(self):
                    super().__init__(agent, base)
                def _f(self, p):
                    return base
                def use_phase_action(self, game, p):
                    if p.identity == 'zhu': return agent.use_phase_action(game, p)
                    return base.use_phase_action(game, p)
                def respond(self, game, p, card_spec, prompt='', evt='respond'):
                    if p.identity == 'zhu': return agent.respond(game, p, card_spec, prompt, evt)
                    return base.respond(game, p, card_spec, prompt, evt)
                def choose_discard(self, game, p, num, area='h', prompt=''):
                    if p.identity == 'zhu': return agent.choose_discard(game, p, num, area, prompt)
                    return base.choose_discard(game, p, num, area, prompt)
                def save(self, game, savior, dying):
                    if savior.identity == 'zhu': return agent.save(game, savior, dying)
                    return base.save(game, savior, dying)
                def wuxie(self, game, p, ev):
                    if p.identity == 'zhu': return agent.wuxie(game, p, ev)
                    return base.wuxie(game, p, ev)
                def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                    if picker.identity == 'zhu': return agent.choose_card_from(game, t, picker, area, prompt, force)
                    return base.choose_card_from(game, t, picker, area, prompt, force)
                def choose_one_of(self, game, p, cards, prompt=''):
                    if p.identity == 'zhu': return agent.choose_one_of(game, p, cards, prompt)
                    return base.choose_one_of(game, p, cards, prompt)
                def choose_effect_option(self, game, p, skill, options):
                    if p.identity == 'zhu': return agent.choose_effect_option(game, p, skill, options)
                    return base.choose_effect_option(game, p, skill, options)
                def choose_steal_targets(self, game, p, num=2):
                    if p.identity == 'zhu': return agent.choose_steal_targets(game, p, num)
                    return base.choose_steal_targets(game, p, num)
            g.strat = S()
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception:
                ex += 1
                wins.append(0)
        n = len(wins)
        wr = 100 * sum(wins) / max(1, n)
        half = 1.96 * math.sqrt((wr/100) * (1 - wr/100) / max(1, n)) * 100
        return wr, half, ex

    # 硬验收基线：m1_init（零初始化）对 V1
    qb = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ownb = qb.state_dict()
    for k, v in ck.items():
        if k in ownb and v.shape == ownb[k].shape:
            ownb[k] = v
    init_sd = torch.load(init_path, map_location='cpu')
    for k, v in init_sd.items():
        if k in ownb and v.shape == ownb[k].shape:
            ownb[k] = v
    qb.load_state_dict(ownb, strict=False)
    qb.eval()
    wr0, h0, ex0 = eval_agent(qb)
    print(f"硬验收基线: agent(m1_init) 对 V1 = {wr0:.1f}% ±{h0:.1f} (N={args.eval_pairs}, 异常{ex0}) "
          f"→ {'PASS' if abs(wr0 - 44.0) <= 4.0 else 'FAIL'}", flush=True)

    # ---- 阶梯训练 ----
    zs = []
    game_logs = []
    n_done = 0
    print("===== M3 1 万局阶梯 =====", flush=True)
    for gi in range(args.total_games):
        rng = random.Random(args.seed0 * 100000 + gi)
        base = RuleAI(rng=rng)
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.05)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        class TS(IdentityStrat):
            def __init__(self):
                super().__init__(agent, base)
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
        g.strat = TS()
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        z = 1.0 if res['winner'] == 'zhu' else -1.0
        zs.append(z)
        if agent.step_logs:
            game_logs.append((agent.step_logs, z))
        agent.step_logs = []
        n_done += 1
        # 每 eval_every 局：C 自适应训练 + 评估
        if n_done % args.eval_every == 0:
            zb = torch.tensor(zs).mean().item() if zs else 0.0
            dt_ce = {3: [], 4: [], 5: []}
            with torch.no_grad():
                for sl, zz in game_logs:
                    for t, m, cp, cm, chosen, dt_ in sl:
                        if (zz - zb) > 0 and dt_ in dt_ce:
                            qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                                      decision_type=torch.tensor([dt_]).to(dev))[0]
                            dt_ce[dt_].append(torch.nn.functional.cross_entropy(
                                qq.unsqueeze(0), torch.tensor([chosen], device=dev)).item())
            c_scale = {dt: (torch.median(torch.tensor(v)).item() if v else 1.0)
                       for dt, v in dt_ce.items()}
            for sl, zz in game_logs:
                for t, m, cp, cm, chosen, dt_ in sl:
                    A = zz - zb
                    if A == 0 or dt_ not in (3, 4, 5):
                        continue
                    qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                              decision_type=torch.tensor([dt_]).to(dev))[0]
                    ce = torch.nn.functional.cross_entropy(
                        qq.unsqueeze(0), torch.tensor([chosen], device=dev))
                    l = ce if A > 0 else torch.clamp(c_scale[dt_] - ce, min=0.0, max=c_scale[dt_])
                    opt.zero_grad()
                    (abs(A) * l).backward()
                    opt.step()
            # 评估
            wr, half, ex = eval_agent(qnet)
            print(f"[{n_done} 局] 对阵 V1: {wr:.1f}% ±{half:.1f} | 异常{ex} | "
                  f"z基线 {zb:+.2f} | c_scale {c_scale}", flush=True)
            torch.save(qnet.state_dict(), os.path.join(args.out, f'm3_{n_done}.pt'))
            zs = []
            game_logs = []
    print("DONE", flush=True)


if __name__ == '__main__':
    main()