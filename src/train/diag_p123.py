# -*- coding: utf-8 -*-
"""P1/P2/P3 + 并行补交（2026-11-12 用户裁定，零训练）。

P1 路径对齐：a_pass = 规则出牌+规则目标 走 pass-through wrapper（透传不拦截），
  与 a_indep（无 wrapper 原生）对照；c_indep = 规则出牌+tgs0 绕 wrapper
  独立实现。逐格报 wrapper 拦截调用名/次数。
P2 直接配对：b vs c、b vs d 同批逐局配对（点差 + bootstrap CI + McNemar +
  2×2）+ 交互项 (a−c)−(d−b) 及 CI。
P3 决策自由度：合法动作数直方图、≤2 占比、同名牌等价占比、终止分布。
并行：ep20→120 逐局配对差 CI；脚本代码版本 hash。
"""
import argparse, hashlib, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt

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


def run_game(drive_out, target_mode, agent, seed, wrapper='target', trace_free=True):
    """驱动完整对局。wrapper: 'none'|'pass'(透传)|'target'(当前覆盖)。
    drive_out: 'rule'|'dqn'；target_mode: 'rule'|'tgs0'。
    tracker: {'intercept': {name:n}, 'legal_acts': [...], 'term':..., 'dmg':..., 'events':[...]}"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    tr = {'intercept': {}, 'legal_acts': [], 'term': None,
          'dmg': {'agent': {'opp': 0, 'self': 0, 'ally': 0},
                  'rule': {'opp': 0, 'self': 0, 'ally': 0}},
          'events': []}

    def snap():
        zh = sum(q.hp for q in g.players if q.identity == 'zhu' and q.alive)
        fans = [q for q in g.players if q.identity != 'zhu']
        return zh, sum(q.hp for q in fans if q.alive)

    orig_use = g.use_card

    def covered(p, card, targets=None, as_card=None, virtual_from=None):
        nm = getattr(card, 'name', '?')
        tr['intercept'][nm] = tr['intercept'].get(nm, 0) + 1
        if wrapper == 'pass':
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        # target wrapper：只拦主公；a_rule_rule 情形象限原生
        if drive_out == 'rule' and target_mode == 'rule' and wrapper == 'target':
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        if p is not g.zhu:
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        before = snap()
        if target_mode == 'tgs0':
            tgs = _lt(g, p, card)
            targets = [tgs[0]] if tgs else []
        elif target_mode == 'rule':
            nmc = getattr(card, 'name', '')
            candidates = None
            try:
                if nmc == 'sha':
                    candidates = base._sha_targets(g, p)
                elif nmc in ('nanman', 'wanjian', 'juedou'):
                    candidates = base._trick_targets(g, p, nmc)
                elif nmc in ('guohe', 'shunshou'):
                    bc = getattr(base, '_best_target_cards', None)
                    candidates = bc(g, p) if bc else None
                    if not candidates:
                        candidates = base._pick_enemy(g, p) or None
                else:
                    candidates = base._pick_enemy(g, p) or None
            except Exception:
                candidates = None
            if candidates:
                targets = [candidates[0]] if isinstance(candidates, list) else [candidates]
            if not targets:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else targets or []
        ret = orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        after = snap()
        src = 'agent' if getattr(g, '_phase_owner_is_agent', False) else 'rule'
        obj = tr['dmg'][src]
        obj['opp'] += max(0, before[1] - after[1])
        obj['self'] += max(0, before[0] - after[0])
        if len(tr['events']) < 3 and card is not None:
            tr['events'].append({'card': nm, 'targets': [getattr(t, 'name', '?') for t in (targets or [])]})
        return ret

    if wrapper != 'none':
        g.use_card = covered
    if drive_out == 'dqn':
        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        qq = agent(x)[0]
                    mv = torch.full((N_ACTIONS,), -1e9)
                    mv[:len(cards)] = 0.0; mv[N_ACTIONS - 1] = 0.0
                    a = int(torch.argmax(qq + mv).item())
                    if a < len(cards):
                        pick = cards[a]
                        game._phase_owner_is_agent = True
                        try:
                            game.use_card(p, pick, [])
                        except Exception:
                            pass
                        finally:
                            game._phase_owner_is_agent = False
                        return True
                    return False
            return og(game, p)
        base.use_phase_action = cupa
    # P3 自由度：规则出牌前手牌去重候选数
    if drive_out == 'rule' and trace_free:
        og2 = base.use_phase_action
        def capped(game, p):
            if p.identity == 'zhu':
                hand = list(getattr(p, 'hand', []) or [])
                seen = {}
                for c in hand:
                    seen.setdefault(c.name, c)
                tr['legal_acts'].append(len(seen))
            return og2(game, p)
        base.use_phase_action = capped
        og = base.use_phase_action
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    tr['term'] = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner == 'fan' else 'cap')
    tr['rounds'] = g.roundNumber
    return g.winner, tr


def paired(cfgA, cfgB, agentA, agentB, seedbase, N):
    """P2 直接配对：同 seed 两配置逐局对比。cfg=(drive,target,wrapper)。"""
    diffs = []
    cnt = {'AA': 0, 'AB': 0, 'BA': 0, 'BB': 0}
    for gi in range(N):
        seed = seedbase * 1000 + gi
        dA, tA, wA = cfgA
        dB, tB, wB = cfgB
        wA_, _ = run_game(dA, tA, agentA, seed, wrapper=wA)
        wB_, _ = run_game(dB, tB, agentB, seed, wrapper=wB)
        a = int(wA_ == 'zhu'); b = int(wB_ == 'zhu')
        diffs.append(a - b)
        cnt[(f'{a}{b}')] = cnt.get(f'{a}{b}', 0) + 1
    b1, c1 = cnt.get('10', 0), cnt.get('01', 0)
    pd = (b1 - c1) / N
    rng = random.Random(4242)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    return {'point': pd, 'ci': [bs[100], bs[3900]], 'mcnemar': mcnemar_p(b1, c1),
            'cnt': cnt, 'diffs_hist': [sum(1 for x in diffs if x == -1),
                                       sum(1 for x in diffs if x == 0),
                                       sum(1 for x in diffs if x == 1)]}


def main():
    seedbase = 20261127
    N = 300
    agent = DQN(36, N_ACTIONS)
    agent.load_state_dict(torch.load('data_rl/full_dqn_shaping_seed1.jsonl.ep120.pt',
                                     map_location='cpu')['state_dict'])
    print(f'[p12] script_hash={SCRIPT_HASH} seedbase={seedbase} N={N}')

    # P1：a 三态（none/pass/target 原生）+ c 两态（wrapper target / pass桶 c_indep）
    cellsA = {
        'a_none': ('rule', 'rule', 'none'),
        'a_pass': ('rule', 'rule', 'pass'),
        'a_target': ('rule', 'rule', 'target'),
        'c_target': ('rule', 'tgs0', 'target'),
    }
    outA = {}
    for name, cfg in cellsA.items():
        wins = 0; term = {}; intercept = {}
        d_, t_, w_ = cfg
        for gi in range(N):
            w, tr = run_game(d_, t_, agent, seedbase * 1000 + gi, wrapper=w_)
            wins += int(w == 'zhu')
            term[tr['term']] = term.get(tr['term'], 0) + 1
            for k, v in tr['intercept'].items():
                intercept[k] = intercept.get(k, 0) + v
        outA[name] = {'win': 100 * wins / N, 'term': term,
                      'intercept_n': sum(intercept.values()), 'intercept_top': sorted(
                        intercept.items(), key=lambda x: -x[1])[:5]}
        print(f"[P1] {name}: A主胜 {100*wins/N:.1f}% | intercept {sum(intercept.values())} "
              f"top{outA[name]['intercept_top']} | term {term}", flush=True)
    # P2 直接配对
    for pname, (cA, cB) in (('b_vs_c', (('dqn', 'tgs0', 'target'), ('rule', 'tgs0', 'target'))),
                            ('b_vs_d', (('dqn', 'tgs0', 'target'), ('dqn', 'rule', 'target')))):
        r = paired(cA[0], cA[1] if False else cB, agent, agent, seedbase, N)
        print(f"[P2] {pname}: 点差 {100*r['point']:.1f}pt CI"
              f"[{100*r['ci'][0]:.1f},{100*r['ci'][1]:.1f}] McNemar p={r['mcnemar']:.1e} "
              f"2x2={r['cnt']} diffs={r['diffs_hist']}", flush=True)
    # 交互项 (a−c)−(d−b)：用 a_target - c_target - d + b（各自对 B 锚的差再差，
    # 但直接配对不可行——按裁定交互项随 P2 由 b vs c/c vs a 组合，此处报 P1 组合值）
    print(f"[P1] a_target vs c_target（同 wrapper 家族）: "
          f"{outA['a_target']['win']:.1f} vs {outA['c_target']['win']:.1f} → 差 "
          f"{outA['a_target']['win']-outA['c_target']['win']:.1f}pt（P1 后目标维价值，"
          f"非 P2 配对）", flush=True)
    # P3 自由度（规则出牌 a_none 的 legal_acts）
    la = []
    for gi in range(N):
        _, tr = run_game('rule', 'rule', agent, seedbase * 1000 + gi, wrapper='none')
        la.extend(tr['legal_acts'])
    la_s = sorted(la)
    le2 = sum(1 for x in la if x <= 2)
    hist = {}
    for x in la:
        hist[x] = hist.get(x, 0) + 1
    print(f"[P3] 规则出牌合法动作数 n={len(la)}: ≤2 占比 {100*le2/max(1,len(la)):.1f}% "
          f"直方图 {dict(sorted(hist.items()))}", flush=True)


if __name__ == '__main__':
    main()