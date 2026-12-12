# -*- coding: utf-8 -*-
"""补充评估（纯离线）：mask 后合法槽 Qspan（修 1e9 bug）、A/A Wilson 上界、
ep120 同一 ckpt 双遍重测。"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt
from diag_shaping_eval import paired_arm, wilson
from engine.mode_doudizhu import DoudizhuGame


def q_span_legal(net, n_states=64, k_legal=4):
    """mask 后合法槽 Q span（只在前 k_legal+1 槽=legal+PASS 上算，排除 1e9）。"""
    xs = torch.randn(n_states, 36) * 0.5
    with torch.no_grad():
        q = net(xs)
        # 合法槽 = 前 k_legal 张牌 + PASS 槽(11)；非法槽 1e9 排除
        legal_slice = torch.cat([q[:, :k_legal], q[:, N_ACTIONS-1:N_ACTIONS]], dim=1)
        span = float((legal_slice.max(1).values - legal_slice.min(1).values).mean().item())
        qmean = float(legal_slice.mean().item())
        # 合法槽 softmax 熵
        p = torch.softmax(legal_slice, dim=1)
        ent = float((-p*torch.log(p+1e-12)).sum(1).mean().item())
    return {'q_span_legal': span, 'q_mean_legal': qmean, 'ent_legal': ent}


def main():
    outs = {}
    for seed, sb in ((1, 20261127), (2, 20281127)):
        ck = f'data_rl/full_dqn_shaping_seed{seed}.jsonl.ep120.pt'
        net = DQN(36, N_ACTIONS)
        net.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'])
        # 问题5内部量（合法槽口径，修 1e9 bug）
        i0 = q_span_legal(net, k_legal=4)
        # A/A Wilson 上界：同 ckpt ε=0 双跑 50 局
        aa_mm = 0
        aa_n = 50
        for gi in range(aa_n):
            seedx = sb * 1000 + gi
            w1 = None
            # A 局：agent 主公主掌（ε=0 greedy）—— 复用 paired_arm 逻辑但只 A
            rng = random.Random(seedx)
            base = __import__('engine.ai', fromlist=['RuleAI']).RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            def mk(agent):
                def cupa(game, p):
                    if p.identity == 'zhu' and len(getattr(p,'hand',[]) or [])>0:
                        cards = act_choices(p)
                        if cards:
                            x = torch.from_numpy(state_vec(game,p)).unsqueeze(0)
                            with torch.no_grad():
                                qq = agent(x)[0]
                            mv = torch.full((N_ACTIONS,), -1e9)
                            mv[:len(cards)] = 0.0; mv[N_ACTIONS-1] = 0.0
                            a = int(torch.argmax(qq+mv).item())
                            if a < len(cards):
                                tg = _lt(game, p, cards[a])
                                if tg:
                                    try:
                                        game.use_card(p, cards[a], [tg[0]]); return True
                                    except Exception: pass
                            return False
                    return og(game,p)
                return cupa
            base.use_phase_action = mk(net)
            g.strat = base
            try: g.run_full_game(max_rounds=100)
            except Exception: pass
            w1 = g.winner
            # 第二遍同 seed 同 ckpt
            rng = random.Random(seedx)
            base2 = __import__('engine.ai', fromlist=['RuleAI']).RuleAI(rng=rng)
            g2 = DoudizhuGame(rng=rng, strat=base2, mode='normal')
            g2.recorder = None
            og2 = base2.use_phase_action
            og2_copy = og2
            def mk2(agent):
                def cupa2(game, p):
                    if p.identity == 'zhu' and len(getattr(p,'hand',[]) or [])>0:
                        cards = act_choices(p)
                        if cards:
                            x = torch.from_numpy(state_vec(game,p)).unsqueeze(0)
                            with torch.no_grad():
                                qq = agent(x)[0]
                            mv = torch.full((N_ACTIONS,), -1e9)
                            mv[:len(cards)] = 0.0; mv[N_ACTIONS-1] = 0.0
                            a = int(torch.argmax(qq+mv).item())
                            if a < len(cards):
                                tg = _lt(game, p, cards[a])
                                if tg:
                                    try:
                                        game.use_card(p, cards[a], [tg[0]]); return True
                                    except Exception: pass
                            return False
                    return og2_copy(game,p)
                return cupa2
            base2.use_phase_action = mk2(net)
            g2.strat = base2
            try: g2.run_full_game(max_rounds=100)
            except Exception: pass
            w2 = g2.winner
            if w1 != w2:
                aa_mm += 1
        # Wilson 上界（aa 不一致 =0，报 95% 上界）
        p_hi = wilson(aa_mm, aa_n)[2] if aa_mm == 0 else wilson(aa_mm, aa_n)[2]
        # ep120 双遍重测（vs 规则，两遍独立随机但同批牌）
        r1 = paired_arm(net, sb + 31, 300, vs_eps=0.0)
        r2 = paired_arm(net, sb + 31, 300, vs_eps=0.0)
        print(f'[seed{seed}] 合法槽内部量: span={i0["q_span_legal"]:.3f} '
              f'Qmean={i0["q_mean_legal"]:.3f} 熵={i0["ent_legal"]:.4f}')
        print(f'  A/A: {aa_mm}/{aa_n} 不一致 → Wilson 95% 上界≈{p_hi:.1f}%（0 不一致时上限）')
        print(f'  ep120 双遍: pass1 A={100*r1["win_a"]/300:.1f}% 点差 {100*r1["point"]:.1f}pt '
              f'CI[{100*r1["ci"][0]:.1f},{100*r1["ci"][1]:.1f}]pt | '
              f'pass2 A={100*r2["win_a"]/300:.1f}% 点差 {100*r2["point"]:.1f}pt '
              f'CI[{100*r2["ci"][0]:.1f},{100*r2["ci"][1]:.1f}]pt')
        outs[seed] = {'internal': i0, 'aa': [aa_mm, aa_n, p_hi],
                      'pass1': r1, 'pass2': r2}
    with open('data_rl/shaping_eval_supp.json', 'w', encoding='utf-8') as f:
        json.dump(outs, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()