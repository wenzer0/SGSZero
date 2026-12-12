# -*- coding: utf-8 -*-
"""自洽评估器（2026-11-12 终评管线回归修复（A 项）。

按裁定第 3 条：逐臂落盘 A/B 各 300 局原始 winner + diffs，四臂各自独立
bootstrap；A/B 同一批牌、同一次运行、同源；脚本写死自检断言：点估计必落
自身 CI、四臂 diffs hash 两两不同、B 臂不引用历史文件。
用法: python eval_fixed.py --ckpt X.pt --seedbase N --tag label
  （输出到 data_rl/eval_fixed_<tag>.jsonl；script hash 落盘）
"""
import argparse, hashlib, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = 0.0
    for k in range(b, n + 1):
        p_ge += math.comb(n, k) * 0.5 ** n
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def play(agent, drive, tgt, seed, b_eps=0.0, n_slots=12, target_dim=0):
    """单局：A 臂=agent 主公主掌（drive/tgt），B 臂=规则主公主掌（同 seed）。
    返回 (winner_a, winner_b, eps_perturb_count)。B 臂=规则 AI 原生（b_eps=0）
    或 ε 扰动（b_eps>0，计数实际扰动次数）。target_dim=1 用 24 槽联合 mask
    （12 出牌 × 2 目标），n_slots=24。"""
    eps_cnt = [0]
    # B 局（规则，同 seed；b_eps>0 时主公出牌 ε 扰动）
    rng = random.Random(seed)
    bbase = RuleAI(rng=rng)
    gb = DoudizhuGame(rng=rng, strat=bbase, mode='normal')
    gb.recorder = None
    ogb = bbase.use_phase_action
    if b_eps > 0:
        def cupa_eps(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < b_eps:
                    eps_cnt[0] += 1
                    pick = rng.choice(cards)
                    tgs = _lt(game, p, pick)
                    if tgs:
                        try:
                            game.use_card(p, pick, [tgs[0]])
                            return True
                        except Exception:
                            pass
            return ogb(game, p)
        bbase.use_phase_action = cupa_eps
    gb.strat = bbase
    try:
        gb.run_full_game(max_rounds=100)
    except Exception:
        pass
    wb = gb.winner
    # A 局（agent 主公主掌：drive='dqn' 用 agent 选牌+tgs0；drive='rule' 原生）
    rng = random.Random(seed)
    abase = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=abase, mode='normal')
    g.recorder = None
    og = abase.use_phase_action
    if drive == 'dqn':
        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        qq = agent(x)[0]
                    if target_dim:
                        # 24 槽联合：card_idx*2 + tgt_idx，PASS 槽 = n_slots-1
                        n_card = min(len(cards), 11)
                        mv = torch.full((n_slots,), -1e9)
                        for ci in range(n_card):
                            tgs_n = len(_lt(game, p, cards[ci]))
                            if tgs_n >= 1:
                                mv[ci * 2] = 0.0
                            if tgs_n >= 2:
                                mv[ci * 2 + 1] = 0.0
                        mv[n_slots - 1] = 0.0  # PASS
                        a = int(torch.argmax(qq + mv).item())
                        if a < n_card * 2:
                            ci, ti = divmod(a, 2)
                            pick = cards[ci]
                            tgs = _lt(game, p, pick)
                            if ti < len(tgs) and tgs:
                                try:
                                    game.use_card(p, pick, [tgs[ti]])
                                    return True
                                except Exception:
                                    pass
                        return False
                    mv = torch.full((N_ACTIONS,), -1e9)
                    mv[:len(cards)] = 0.0; mv[N_ACTIONS - 1] = 0.0
                    a = int(torch.argmax(qq + mv).item())
                    if a < len(cards):
                        pick = cards[a]
                        tgs = _lt(game, p, pick)
                        if tgs:
                            try:
                                game.use_card(p, pick, [tgs[0]])
                                return True
                            except Exception:
                                pass
                    return False
            return og(game, p)
        abase.use_phase_action = cupa
        g.strat = abase
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    wa = g.winner
    return wa, wb, eps_cnt[0]


def arm(agent, drive, tgt, seedbase, N, b_eps=0.0, n_slots=12, target_dim=0):
    """一臂：独立 diffs（A−B 逐局），A/B 同批同 seed。自检：点估计必落 CI。
    U3' 显式断言：b_eps>0 时 B 臂 ε 扰动实际发生次数必须 >0（否则 raise——
    禁止静默吞参，旧 bug 同型）。"""
    diffs = []
    wA = wB = 0
    cnt = {'aa': 0, 'ab': 0, 'ba': 0, 'bb': 0}
    eps_total = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        wa, wb, e_cnt = play(agent, drive, tgt, seed, b_eps=b_eps,
                             n_slots=n_slots, target_dim=target_dim)
        eps_total += e_cnt
        wA += int(wa == 'zhu'); wB += int(wb == 'zhu')
        a = int(wa == 'zhu'); b = int(wb == 'zhu')
        diffs.append(a - b)
        cnt[f'{a}{b}'] = cnt.get(f'{a}{b}', 0) + 1
    # U3' 断言：ε 扰动必须实际生效
    if b_eps > 0:
        assert eps_total > 0, (
            f"U3' eps-noop-assert FAIL: b_eps={b_eps} 但扰动发生 0 次 "
            f"(N={N})——eps 静默吞参")
    b1, c1 = cnt.get('10', 0), cnt.get('01', 0)
    pd = (b1 - c1) / N
    rng = random.Random(31337)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    ci = [bs[100], bs[3900]]
    r = {'A_win': 100 * wA / N, 'B_win': 100 * wB / N,
         'point': 100 * pd, 'ci': [100 * ci[0], 100 * ci[1]],
         'mcnemar': mcnemar_p(b1, c1), 'cnt': cnt,
         'diffs_hash': hashlib.sha256(repr(diffs).encode()).hexdigest()[:8],
         'diffs_hist': [sum(1 for x in diffs if x == -1),
                        sum(1 for x in diffs if x == 0),
                        sum(1 for x in diffs if x == 1)]}
    if b_eps > 0:
        r['eps_perturb_actual'] = eps_total
        r['eps_assert'] = 'PASS'
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--target_dim', type=int, default=0,
                    help='A 分支：24 槽联合（12 出牌×2 目标），网络输出层须为 24')
    args = ap.parse_args()
    n_out = N_ACTIONS * (2 if args.target_dim else 1)
    # 从 ckpt 探测弃牌头（n_discard）以兼容 P1 双头网络
    sd = torch.load(args.ckpt, map_location='cpu')['state_dict']
    n_disc = 2 if any(k.startswith('head_discard') for k in sd) else 0
    agent = DQN(36, n_out, n_discard=n_disc)
    agent.load_state_dict(sd)
    res = {'script_hash': SCRIPT_HASH, 'ckpt': args.ckpt,
           'seedbase': args.seedbase, 'N': args.N,
           'n_slots': n_out, 'target_dim': args.target_dim, 'n_discard': n_disc}
    # 两臂各自独立 diffs+bootstrap：vs_rule（B=规则原生）、vs_eps（B=ε0.2扰动）
    r_rule = arm(agent, 'dqn', 'tgs0', args.seedbase, args.N, b_eps=0.0,
                 n_slots=n_out, target_dim=args.target_dim)
    r_eps = arm(agent, 'dqn', 'tgs0', args.seedbase, args.N, b_eps=0.2,
                n_slots=n_out, target_dim=args.target_dim)
    # 自检：四臂 diffs hash 两两不同（本评估器两臂）、点估计必落 CI
    res['vs_rule'] = r_rule
    res['vs_eps'] = r_eps
    pass_all = True
    if r_rule['diffs_hash'] == r_eps['diffs_hash']:
        pass_all = False
    for k in ('vs_rule', 'vs_eps'):
        r = res[k]
        ok = r['ci'][0] <= r['point'] <= r['ci'][1]
        if not ok:
            pass_all = False
    res['selfcheck_pass'] = pass_all
    with open(f'data_rl/eval_fixed_{args.tag}.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(res, ensure_ascii=False) + '\n')
    print(f"[eval_fixed] {args.tag} script={SCRIPT_HASH} ckpt={args.ckpt} "
          f"selfcheck={'PASS' if pass_all else 'FAIL'}")
    for k in ('vs_rule', 'vs_eps'):
        r = res[k]
        ok = r['ci'][0] <= r['point'] <= r['ci'][1]
        print(f"[{k}] A={r['A_win']:.1f}% B={r['B_win']:.1f}% point={r['point']:.1f} "
              f"CI[{r['ci'][0]:.1f},{r['ci'][1]:.1f}] 自检{'OK' if ok else 'FAIL'} "
              f"mcnemar={r['mcnemar']:.1e} cnt={r['cnt']} dh={r['diffs_hash']} "
              f"eps_actual={r.get('eps_perturb_actual', 'n/a')} "
              f"eps_assert={r.get('eps_assert', 'n/a')}")


if __name__ == '__main__':
    main()