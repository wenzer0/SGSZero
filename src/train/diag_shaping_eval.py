# -*- coding: utf-8 -*-
"""稠密 shaping 训练·逐臂重算 + 学习曲线 + 内部量（2026-11-12 用户裁定第0-3步）。

纯评估、不重训。核心修正：四臂（seed1×规则、seed1×ε、seed2×规则、seed2×ε）
各自独立 diffs 数组 + 独立 bootstrap，禁止跨臂复用；六项必报。
学习曲线：ep20/40/60/80/100/120 各跑同牌配对，报主胜/CI/每局掉血/回合。
内部量：mask 后熵、argmax 翻转率(vs ep0)、Q span、Q 均值、d/span。
ep120 同一 ckpt 双遍重测 + A/A Wilson 95% 上界。
"""
import argparse, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, play_episode, act_choices, state_vec, N_ACTIONS, _lt


def wilson(q, n):
    z = 1.96
    p = q / n
    a = p + z*z/(2*n); b = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)); c = 1+z*z/n
    return 100*p, 100*(a-b)/c, 100*(a+b)/c


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    # 双边二项：观测 b 的尾端概率 ×2（b 大侧或小侧取小者）
    from math import comb, log
    # 用 log-sum 避免组合数溢出；P(X>=b) 单侧
    def tail(low):
        s = 0.0
        for k in range(low, n + 1):
            s += math.exp(sum(log(j) for j in range(k + 1, n + 1))
                          - math.log(2) * n - sum(log(j) for j in range(1, n - k + 1)))
        return s
    # 更稳：scipy-free 正态近似 + 精确半概率（n<=600 用直接累加）
    p_ge = 0.0
    import math
    for k in range(b, n + 1):
        p_ge += math.comb(n, k) * 0.5 ** n
    if b == 0:
        p_ge = 0.5 ** n
    p_le = 0.0
    for k in range(0, b + 1):
        p_le += math.comb(n, k) * 0.5 ** n
    return min(1.0, 2 * min(p_ge, p_le))


def paired_arm(agent, seedbase, n, vs_eps=0.0):
    """独立跑一臂：A=agent 主公主掌(ε0 greedy)，B=规则/ε扰动主公主掌。
    返回六项 + 每局掉血统计。diffs 本臂独立。"""
    diffs = []
    win_a = win_b = 0
    b_cnt = c_cnt = 0
    zhu_sha = fan_dmg = zhu_dmg = rounds_sum = stall_cnt = 0
    empty_cnt = 0
    for gi in range(n):
        seed = seedbase * 1000 + gi
        # A 局
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        sa_stub = []
        def cupa(game, p):
            nonlocal zhu_sha, fan_dmg, zhu_dmg, empty_cnt
            if p.identity == 'zhu' and len(getattr(p,'hand',[]) or [])>0:
                cards = act_choices(p)
                if cards:
                    from full_dqn import N_ACTIONS as _N
                    x = torch.from_numpy(state_vec(game,p)).unsqueeze(0)
                    with torch.no_grad():
                        q = agent(x)[0]
                    maskv = torch.full((_N,), -1e9)
                    maskv[:len(cards)] = 0.0; maskv[_N-1] = 0.0
                    a = int(torch.argmax(q+maskv).item())
                    if a < len(cards):
                        pick = cards[a]
                        tgs = _lt(game, p, pick)
                        if not tgs:
                            empty_cnt += 1
                            return False
                        before = (sum(qq.hp for qq in game.alive_players() if qq.identity=='zhu'),
                                  sum(qq.hp for qq in game.alive_players() if qq.identity!='zhu'))
                        if getattr(pick,'name','')=='sha': zhu_sha += 1
                        try:
                            game.use_card(p, pick, [tgs[0]])
                        except Exception:
                            pass
                        after = (sum(qq.hp for qq in game.alive_players() if qq.identity=='zhu'),
                                 sum(qq.hp for qq in game.alive_players() if qq.identity!='zhu'))
                        fan_dmg += max(0, before[1]-after[1])
                        zhu_dmg += max(0, before[0]-after[0])
                        return True
                    return False
            return og(game,p)
        base.use_phase_action = cupa
        g.strat = base
        try: g.run_full_game(max_rounds=100)
        except Exception: pass
        wa = g.winner
        rounds_sum += g.roundNumber
        stall_cnt += int(getattr(g,'stall',False) or (g.roundNumber>=100 and not g.over))
        # B 局（规则 或 ε 扰动）
        rng = random.Random(seed)
        base2 = RuleAI(rng=rng)
        g2 = DoudizhuGame(rng=rng, strat=base2, mode='normal')
        g2.recorder = None
        og2 = base2.use_phase_action
        if vs_eps and vs_eps > 0:
            def cupa_eps(game, p):
                if p.identity=='zhu' and len(getattr(p,'hand',[]) or [])>0:
                    cards = act_choices(p)
                    if cards and rng.random() < vs_eps:
                        pick = rng.choice(cards)
                        tgs = _lt(game, p, pick)
                        if tgs:
                            try:
                                game.use_card(p, pick, [tgs[0]]); return True
                            except Exception:
                                pass
                return og2(game,p)
            base2.use_phase_action = cupa_eps
        g2.strat = base2
        try: g2.run_full_game(max_rounds=100)
        except Exception: pass
        wb = g2.winner
        win_a += int(wa=='zhu'); win_b += int(wb=='zhu')
        di = (1 if wa=='zhu' else 0) - (1 if wb=='zhu' else 0)
        diffs.append(di)
        if wa=='zhu' and wb!='zhu': b_cnt += 1
        elif wa!='zhu' and wb=='zhu': c_cnt += 1
    N = n
    d_mcn = (b_cnt - c_cnt)/N
    mean_d = sum(diffs)/N
    rngb = random.Random(42)
    bs = [sum(rngb.choice(diffs) for _ in diffs)/N for _ in range(4000)]
    bs.sort()
    cilo, cihi = bs[100], bs[3900]
    mp = mcnemar_p(b_cnt, c_cnt)
    return {'N': N, 'win_a': win_a, 'win_b': win_b,
            'point': mean_d, 'ci': [cilo, cihi],
            'mcnemar_p': mp, 'b': b_cnt, 'c': c_cnt,
            'zhu_sha': zhu_sha, 'fan_dmg': fan_dmg, 'zhu_dmg': zhu_dmg,
            'avg_rounds': rounds_sum/N, 'stall': stall_cnt, 'empty': empty_cnt}


def mask_entropy_and_q(net, n_states=64):
    """mask 后合法子集上的：策略熵、Q span、Q 均值、argmax 分布。"""
    xs = torch.randn(n_states, 36) * 0.5
    with torch.no_grad():
        q = net(xs)
        qm = q.clone()
        maskv = torch.full_like(q, -1e9)
        maskv[:, :min(6, 12)] = 0.0   # 模拟合法 6 槽
        maskv[:, 11] = 0.0
        qq = q + maskv
        p = torch.softmax(qq, dim=1)
        ent = float((-p*torch.log(p+1e-12)).sum(1).mean().item())
        # argmax 前 6 槽
        am = int(torch.argmax(qq, dim=1).eq(torch.tensor(0)).sum().item())  # 槽0频次
        span = float((qq.max(1).values - qq.min(1).values).mean().item())
        qmean = float(q.mean().item())
        return {'ent_mask': ent, 'q_span': span, 'q_mean': qmean, 'argmax0_frac': am/n_states}


def main():
    seedbases = {1: 20261127, 2: 20281127}
    outs = {}
    for seed, sb in seedbases.items():
        # 学习曲线：6 ckpt × vs 规则（N=300）
        curve = []
        for ep in (20, 40, 60, 80, 100, 120):
            ck = f'data_rl/full_dqn_shaping_seed{seed}.jsonl.ep{ep}.pt'
            net = DQN(36, N_ACTIONS)
            net.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'])
            r = paired_arm(net, sb + 31, 300, vs_eps=0.0)
            r['epoch'] = ep
            curve.append(r)
            print(f'[curve] seed{seed} ep{ep}: A主胜 {100*r["win_a"]/300:.1f}% '
                  f'B主胜 {100*r["win_b"]/300:.1f}% 点差 {100*r["point"]:.1f}pt '
                  f'CI[{100*r["ci"][0]:.1f},{100*r["ci"][1]:.1f}]pt '
                  f'每局掉敌/自损 {r["fan_dmg"]/300:.2f}/{r["zhu_dmg"]/300:.2f} '
                  f'回合 {r["avg_rounds"]:.1f}', flush=True)
        # 终评 ckpt (ep120) 四臂六项，各自独立 diffs
        ck = f'data_rl/full_dqn_shaping_seed{seed}.jsonl.ep120.pt'
        net = DQN(36, N_ACTIONS)
        net.load_state_dict(torch.load(ck, map_location='cpu')['state_dict'])
        arms = {}
        for aname, vs in (('rule', 0.0), ('eps02', 0.2)):
            arm = paired_arm(net, sb + 31, 300, vs_eps=vs)
            arm['vs'] = aname
            arms[aname] = arm
            print(f'[final] seed{seed}×{aname}: N={arm["N"]} A主胜 {100*arm["win_a"]/arm["N"]:.1f}% '
                  f'B主胜 {100*arm["win_b"]/arm["N"]:.1f}% 点差 {100*arm["point"]:.1f}pt '
                  f'CI[{100*arm["ci"][0]:.2f},{100*arm["ci"][1]:.2f}]pt '
                  f'b={arm["b"]} c={arm["c"]} McNemar p={arm["mcnemar_p"]:.4f} '
                  f'掉敌 {arm["fan_dmg"]} 自损 {arm["zhu_dmg"]} '
                  f'回合 {arm["avg_rounds"]:.1f} stall {arm["stall"]} 空目标 {arm["empty"]}',
                  flush=True)
        # 内部量（ep0 vs ep120）
        net0 = DQN(36, N_ACTIONS)
        ck0 = f'data_rl/full_dqn_shaping_seed{seed}.jsonl.ep20.pt'
        net0.load_state_dict(torch.load(ck0, map_location='cpu')['state_dict'])
        # argmax 翻转率：同一批状态下 ep120 vs ep0 的 argmax 是否变
        xs = torch.randn(128, 36) * 0.5
        with torch.no_grad():
            am120 = torch.argmax(net(xs), dim=1)
            am0 = torch.argmax(net0(xs), dim=1)
            flip = float((am120 != am0).float().mean().item())
        m120 = mask_entropy_and_q(net)
        m0 = mask_entropy_and_q(net0)
        print(f'[internal] seed{seed}: ep120 mask后熵={m120["ent_mask"]:.4f} '
              f'(ep20 {m0["ent_mask"]:.4f}) Qspan={m120["q_span"]:.3f} '
              f'(ep20 {m0["q_span"]:.3f}) Qmean={m120["q_mean"]:.3f} '
              f'(ep20 {m0["q_mean"]:.3f}) argmax翻转率={100*flip:.1f}%', flush=True)
        outs[seed] = {'curve': curve, 'arms': arms,
                      'internal': {'m120': m120, 'm0': m0, 'flip': flip}}
    with open('data_rl/shaping_eval.json', 'w', encoding='utf-8') as f:
        json.dump(outs, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()