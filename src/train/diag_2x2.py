# -*- coding: utf-8 -*-
"""2×2 方差分解（2026-11-12 用户裁定最高优先级，纯评估零训练 N=300）。

主公策略拆两因子：出牌选择（DQN / 规则）× 目标选择（tgs[0] / 规则打分）。
四格（全同批牌、ε=0、逐格独立配对、独立 diffs/bootstrap）：
  (a) 规则出牌 + 规则目标 = 基准（期望 ≈52.3%/44.3%）
  (b) DQN 出牌 + tgs[0]   = 已有臂（期望 4.0%/8.0%）
  (c) 规则出牌 + tgs[0]   = E1（新跑）
  (d) DQN 出牌 + 规则目标 = E3（新跑）
统一实现：use_card wrapper 覆盖目标选择（tgs0 = legal_targets[0]；
rule = 规则打分 _sha_targets/_trick_targets）；use_phase_action 决定出牌。
每格报：N、A胜、B胜、点差、bootstrap CI、McNemar p、2×2配对表、
diffs 分布、掉血分解（agent出牌/规则出牌、敌/我/同阵营）、终止条件。
"""
import argparse, json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = 0.0
    for k in range(b, n + 1):
        p_ge += math.comb(n, k) * 0.5 ** n
    if b == 0:
        p_ge = 0.5 ** n
    p_le = 0.0
    for k in range(0, b + 1):
        p_le += math.comb(n, k) * 0.5 ** n
    return min(1.0, 2 * min(p_ge, p_le))


def run_cell(drive_out, target_mode, agent, seed, trace=False):
    """单局。drive_out='rule'|'dqn'；target_mode='tgs0'|'rule'。
    返回 (winner, stats)。掉血分解（逐阶段 use_card wrapper 前后采样）：
    dmg_by_src = {agent: {'killed_opponent', 'killed_self', 'killed_ally'},
                  rule: {...}}；term 终止条件；events trace。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    st = {'dmg_by_src': {}, 'rounds': 0, 'term': None,
          'agent_used': 0, 'events': []}

    def snap_hp():
        zh = sum(q.hp for q in g.players if q.identity == 'zhu' and q.alive)
        fans = [q for q in g.players if q.identity != 'zhu']
        fh = sum(q.hp for q in fans if q.alive)
        return zh, fh, dict((q.name, q.hp) for q in fans)

    # use_card wrapper：目标选择 + 掉血采样
    orig_use = g.use_card

    def covered(p, card, targets=None, as_card=None, virtual_from=None):
        # a 格（rule出牌 + rule目标）= 原生规则：不覆盖任何目标
        if drive_out == 'rule' and target_mode == 'rule':
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        # 只拦截主公(zhu)的 use_card；农民/技能走规则原目标（不污染对比）
        if p is not g.zhu:
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        src_key = 'agent' if getattr(g, '_phase_owner_is_agent', False) else 'rule'
        before = snap_hp()
        obj = st['dmg_by_src'].setdefault(src_key, {'kill_opp': 0, 'kill_self': 0, 'kill_ally': 0})
        if card is not None and target_mode == 'tgs0':
            tgs = _lt(g, p, card)
            targets = [tgs[0]] if tgs else []
        elif card is not None and target_mode == 'rule':
            nm = getattr(card, 'name', '')
            candidates = None
            try:
                if nm == 'sha':
                    candidates = base._sha_targets(g, p)
                elif nm in ('nanman', 'wanjian', 'juedou'):
                    candidates = base._trick_targets(g, p, nm)
                elif nm in ('guohe', 'shunshou'):
                    # 规则 AI 拆/顺目标 = 三区打分（_best_target_cards）
                    bc = getattr(base, '_best_target_cards', None)
                    if bc is not None:
                        lst = bc(g, p)
                        candidates = lst if lst else None
                    if not candidates:
                        candidates = base._pick_enemy(g, p) or None
                else:
                    candidates = base._pick_enemy(g, p) or None
            except Exception:
                candidates = None
            if candidates:
                if isinstance(candidates, list):
                    targets = [candidates[0]] if candidates else None
                else:
                    targets = [candidates]
            if not targets:
                tgs = _lt(g, p, card)
                targets = [tgs[0]] if tgs else targets or []
        ret = orig_use(p, card, targets or [], as_card=as_card,
                       virtual_from=virtual_from)
        after = snap_hp()
        d_opp = max(0, before[1] - after[1])
        d_self = max(0, before[0] - after[0])
        for qn, hp0 in before[2].items():
            h1 = after[2].get(qn, hp0)
            if h1 < hp0:
                obj['kill_ally'] += (hp0 - h1)
        obj['kill_opp'] += d_opp
        obj['kill_self'] += d_self
        if trace and len(st['events']) < 3 and card is not None:
            st['events'].append({'card': getattr(card, 'name', '?'),
                                 'targets': [getattr(t, 'name', '?') for t in (targets or [])],
                                 'd_opp': d_opp, 'd_self': d_self})
        return ret

    g.use_card = covered
    if drive_out == 'rule':
        pass
    else:  # dqn
        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = agent(x)[0]
                    mv = torch.full((N_ACTIONS,), -1e9)
                    mv[:len(cards)] = 0.0; mv[N_ACTIONS - 1] = 0.0
                    a = int(torch.argmax(q + mv).item())
                    if a < len(cards):
                        pick = cards[a]
                        game._phase_owner_is_agent = True
                        try:
                            game.use_card(p, pick, [])
                            st['agent_used'] += 1
                        except Exception:
                            pass
                        finally:
                            game._phase_owner_is_agent = False
                        return True
                    return False
            return og(game, p)
        base.use_phase_action = cupa
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    st['rounds'] = g.roundNumber
    if g.winner == 'zhu':
        st['term'] = 'zhu_win'
    elif g.winner == 'fan':
        st['term'] = 'fan_win'
    elif g.roundNumber >= 100:
        st['term'] = 'round_cap'
    else:
        st['term'] = 'unk'
    return g.winner, st


def main():
    seedbase = 20261127
    N = 300
    ckpt = 'data_rl/full_dqn_shaping_seed1.jsonl.ep120.pt'
    agent = DQN(36, N_ACTIONS)
    agent.load_state_dict(torch.load(ckpt, map_location='cpu')['state_dict'])

    cells = {
        'a_rule__rule': ('rule', 'rule'),
        'b_dqn__tgs0': ('dqn', 'tgs0'),
        'c_rule__tgs0': ('rule', 'tgs0'),
        'd_dqn__rule': ('dqn', 'rule'),
    }
    for cname, (drive, tgt) in cells.items():
        diffs = []
        win_a = win_b = 0
        cnt = {'aa': 0, 'ab': 0, 'ba': 0, 'bb': 0}
        dneg = dzero = dpos = 0
        rounds_sum = 0
        term = {}
        dmg_rows = []
        events = []
        for gi in range(N):
            seed = seedbase * 1000 + gi
            wa, sta = run_cell(drive, tgt, agent, seed, trace=(cname == 'a_rule__rule'))
            # B 局（规则×规则）
            wb, stb = run_cell('rule', 'rule', agent, seed)
            win_a += int(wa == 'zhu')
            win_b += int(wb == 'zhu')
            di = (1 if wa == 'zhu' else 0) - (1 if wb == 'zhu' else 0)
            diffs.append(di)
            if wa == 'zhu' and wb == 'zhu':
                cnt['aa'] += 1
            elif wa == 'zhu':
                cnt['ab'] += 1
            elif wb == 'zhu':
                cnt['ba'] += 1
            else:
                cnt['bb'] += 1
            if di > 0: dpos += 1
            elif di < 0: dneg += 1
            else: dzero += 1
            rounds_sum += sta['rounds']
            term[sta['term']] = term.get(sta['term'], 0) + 1
            for src, v in sta['dmg_by_src'].items():
                dmg_rows.append({'src': src, **v})
            if sta['events']:
                events.extend(sta['events'])
        b, c = cnt['ab'], cnt['ba']
        d = (b - c) / N
        rng = random.Random(77)
        bs = [sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000)]
        bs.sort()
        cl, ch = bs[100], bs[3900]
        mp = mcnemar_p(b, c)
        # 掉血分解汇总
        dmg_agent_opp = sum(v.get('kill_opp', 0) for k, v in st_dmg[0] if k == 'agent') if False else 0
        print(f"[cell] {cname} ({drive}出牌,{tgt}目标): N={N} "
              f"A主胜 {100*win_a/N:.1f}% B主胜 {100*win_b/N:.1f}% "
              f"点差 {100*d:.1f}pt CI[{100*cl:.1f},{100*ch:.1f}]pt "
              f"McNemar p={mp:.1e} 2x2[A胜B胜={cnt['aa']},A胜B负={cnt['ab']},"
              f"A负B胜={cnt['ba']},A负B负={cnt['bb']}] "
              f"diffs(-/0/+)=[{dneg},{dzero},{dpos}] 回合 {rounds_sum/N:.1f} 终止{term}")
        # 掉血按来源汇总（agent 出牌 / 规则出牌造成的：敌方/己方/同阵营）
        agg = {'agent': {'opp': 0, 'self': 0, 'ally': 0},
               'rule': {'opp': 0, 'self': 0, 'ally': 0}}
        for src in agg:
            for r in dmg_rows:
                if r.get('src') == src:
                    agg[src]['opp'] += r.get('kill_opp', 0)
                    agg[src]['self'] += r.get('kill_self', 0)
                    agg[src]['ally'] += r.get('kill_ally', 0)
        print(f"    [掉血分解] agent出牌造成 敌={agg['agent']['opp']} 己={agg['agent']['self']} "
              f"盟={agg['agent']['ally']} | rule出牌造成 敌={agg['rule']['opp']} "
              f"己={agg['rule']['self']} 盟={agg['rule']['ally']}")
        if cname == 'a_rule__rule' and events:
            print(f"    [trace] 前3事件: {events[:3]}")


if __name__ == '__main__':
    main()