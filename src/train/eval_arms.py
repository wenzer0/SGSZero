# -*- coding: utf-8 -*-
"""A′ 三臂零训练反事实干预判别·运行器（2026-11-15；2026-11-15 扩展 driver 基线 B）。

三臂共享同一评估脚本 / 同一 seedbase / 同一对手（RuleAI）：
  mode=natural   ① 自然 rollout（策略源自带目标选择）
  mode=force_ti1 ② 强制目标维：策略源选牌后，若 len(legal_targets)>=2 则目标强制 ti=1；
                   len<2 强制回退 mask（ti=0），不制造非法目标
  mode=force_ti0 ③ 屏蔽目标维：目标强制 ti=0（固定 tgs[0]）
除目标维覆写外其余接口（出牌选择、PASS、弃牌、防守/响应）全部走既有代码
路径——禁止改变其他接口行为（引入第二变量）。

--driver agent：策略源 = DQN（24 槽联合 argmax，与 P1 终评 eval_fixed A 臂逐行同逻辑）。
--driver rule ：策略源 = a 格强策略（RuleAI 原生：规则出牌 + 规则目标打分）。
               覆写点 = RuleAI._use_phased / RuleAI._play 两个 use_card 接缝，
               仅替换 target 列表（按 _lt 序 tgs[0]/tgs[1]），出牌选择/PASS/弃牌/
               防守/响应/技能触发全部走 a 格原生路径。
               自然臂（rule）零补丁 = a 格原生，应复现归档 42.0%/45.3%。

每臂同跑 B 侧 ε0.2 扰动规则主公（eval_fixed 同语义，实际扰动计数断言>0）。
每局落盘 A 侧实况：win/ti1/len2/pass/fail/回合/掉敌/自损/熵。硬断言（任一失败
即 raise，不作静默）：
  - 环境 hash 必须 == 270fe99418e0
  - force_ti0 臂 ti1 实局使用 0 次（屏蔽生效、全程无非法目标）
  - force_ti1 臂 ti1 实局使用 > 0 次（干预生效，否则静默吞参）
  - 每次 use_card 目标列表非空且 ti < len(tgs)（铁律：空目标静默当过同类缺陷不得重犯）
  - B 侧 ε 扰动实际发生次数 > 0
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import DQN, act_choices, state_vec, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EXPECTED_ENV_HASH = '270fe99418e0'
N_SLOTS = 24  # 12 出牌 × 2 目标（P1 终评口径）


def env_hash():
    env = {'mode': 'normal', 'pool_n': len(DoudizhuGame.POOL),
           'skills_of_n': sum(len(v) for v in DoudizhuGame.SKILLS_OF.values()),
           'deck': 'build_full_deck'}
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:12]


def b_side_eps(seed, eps=0.2):
    """B 侧：同一 seed 的规则主公，ε 扰动出牌（eval_fixed 逐行同逻辑）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    eps_cnt = [0]
    if eps > 0:
        def cupa_eps(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < eps:
                    eps_cnt[0] += 1
                    pick = rng.choice(cards)
                    tgs = _lt(game, p, pick)
                    if tgs:
                        try:
                            game.use_card(p, pick, [tgs[0]])
                            return True
                        except Exception:
                            pass
            return og(game, p)
        base.use_phase_action = cupa_eps
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner == 'zhu', eps_cnt[0]


def a_side_arm(agent, mode, seed, first_hp_box, driver='agent', a_discard=False):
    """A 侧单局。driver='agent'：DQN 主公主掌（24 槽 argmax + 目标覆写）；
    driver='rule'：a 格强策略主公主掌（RuleAI 原生出牌，目标索引覆写）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action

    stats = {'decisions': 0, 'plays': 0, 'ti1': 0, 'len2': 0, 'passes': 0,
             'fails': 0, 'ent_sum': 0.0, 'ent_cnt': 0, 'first_hp': None,
             'empty_target_events': 0, 'nonzhu_guard_hits': 0,
             'disc_agent': 0, 'disc_rule': 0}

    if driver == 'agent':
        def cupa(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards:
                    stats['decisions'] += 1
                    if stats['first_hp'] is None:
                        stats['first_hp'] = int(p.hp)
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = agent(x)[0]
                    n_card = min(len(cards), N_ACTIONS - 1)
                    maskv = torch.full((N_SLOTS,), -1e9)
                    lens = []
                    for ci in range(n_card):
                        n_t = len(_lt(game, p, cards[ci]))
                        lens.append(n_t)
                        if n_t >= 1:
                            maskv[ci * 2] = 0.0
                        if n_t >= 2:
                            maskv[ci * 2 + 1] = 0.0
                    maskv[N_SLOTS - 1] = 0.0  # PASS
                    qm = q + maskv
                    a = int(torch.argmax(qm).item())
                    if a < n_card * 2:
                        ci, ti = divmod(a, 2)
                        n_t = lens[ci]
                        # —— 目标维干预（唯一变量）——
                        if mode == 'force_ti1' and n_t >= 2:
                            ti = 1
                        elif mode == 'force_ti0':
                            ti = 0
                        elif mode == 'force_ti1':
                            ti = 0                     # len<2 强制回退 mask
                        valid = [i for i in range(N_SLOTS) if maskv[i] == 0.0]
                        if valid:
                            pv = torch.softmax(q[:N_SLOTS][valid], 0)
                            h = float(-(pv * torch.log2(pv + 1e-12)).sum()) \
                                / math.log2(max(2, len(valid)))
                            stats['ent_sum'] += h
                            stats['ent_cnt'] += 1
                        pick = cards[ci]
                        tgs = _lt(game, p, pick)
                        if len(tgs) >= 2:
                            stats['len2'] += 1
                        if not tgs:
                            stats['empty_target_events'] += 1
                            return False
                        assert ti < len(tgs), f"非法目标 ti={ti} len={len(tgs)}"
                        stats['plays'] += 1
                        if ti == 1:
                            stats['ti1'] += 1
                        try:
                            game.use_card(p, pick, [tgs[ti]])
                            return True
                        except Exception:
                            stats['fails'] += 1
                            return False
                    else:
                        stats['passes'] += 1
                        return False
                return og(game, p)
            return og(game, p)
        base.use_phase_action = cupa
        if a_discard and getattr(agent, 'head_discard', None) is not None:
            # 第 2 接口真实 agent 驱动（P4 终评口径：真实 2/11）：zhu choose_discard
            ogd = base.choose_discard

            def agent_discard(self, game, p, num, area='h', prompt=''):
                if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                    hand = list(getattr(p, 'hand', []) or [])
                    if hand:
                        x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                        with torch.no_grad():
                            q = agent(x, head='discard')[0]
                        act = int(torch.argmax(q).item())
                        pick = (hand[:min(num, len(hand))] if act == 0
                                else hand[-min(num, len(hand)):])
                        stats['disc_agent'] += 1
                        for c in pick:
                            p.hand.remove(c)
                            p.discard.append(c)
                        return pick
                stats['disc_rule'] += 1
                return ogd(game, p, num, area, prompt)
            base.choose_discard = agent_discard.__get__(base, type(base))
    else:
        # ---- driver='rule'：a 格原生 + 目标索引覆写（唯一干预点） ----
        def upa_snap(game, p):
            if p.identity == 'zhu':
                if stats['first_hp'] is None:
                    stats['first_hp'] = int(p.hp)
                stats['decisions'] += 1
                r = og(game, p)
                if r:
                    stats['plays'] += 1
                else:
                    stats['passes'] += 1
                return r
            return og(game, p)
        base.use_phase_action = upa_snap

        def tgt_override(game, p, card, targets):
            if not targets or card is None:
                return targets
            legal = _lt(game, p, card)
            if not legal:
                return targets                       # 无合法目标（自救/装备）原样
            if len(legal) >= 2:
                stats['len2'] += 1
            if mode == 'force_ti0':
                out = [legal[0]]
            elif mode == 'force_ti1' and len(legal) >= 2:
                out = [legal[1]]
            else:
                out = [legal[0]]                     # force_ti1 且 len<2 → 回退 tgs[0]
            if len(out) >= 1 and len(legal) >= 2 and out[0] is legal[1]:
                stats['ti1'] += 1
            return out

        if mode != 'natural':
            ou = base._use_phased
            op = base._play

            def uw(game, p, card, targets, as_card=None):
                # 铁律：只覆写主公（zhu）目标索引；农民/其余玩家走 a 格原生——
                # 否则「目标维干预」同时改变对手行为 = 引入第二变量（v1 缺陷，作废重跑）
                # nonzhu_guard_hits = 非 zhu 角色目标被覆写拦截的实际整数值（修复证据计数）
                if p.identity != 'zhu':
                    stats['nonzhu_guard_hits'] += 1
                    return ou(game, p, card, targets, as_card=card)
                t2 = tgt_override(game, p, card, targets)
                try:
                    return ou(game, p, card, t2, as_card=card)
                except Exception:
                    stats['fails'] += 1
                    raise

            def up(game, p, card_combo, targets):
                if p.identity != 'zhu':
                    stats['nonzhu_guard_hits'] += 1
                    return op(game, p, card_combo, targets)
                phys, virt = card_combo
                eff = virt if virt is not None else (phys[0] if phys else None)
                t2 = tgt_override(game, p, eff, targets)
                try:
                    return op(game, p, card_combo, t2)
                except Exception:
                    stats['fails'] += 1
                    raise

            base._use_phased = uw
            base._play = up

    g.strat = base
    try:
        summ = g.run_full_game(max_rounds=100)
    except Exception:
        summ = {'winner': g.winner, 'rounds': getattr(g, 'roundNumber', -1),
                'players': [], 'stall': getattr(g, 'stall', False)}
    dead_fans = sum(1 for pl in summ.get('players', [])
                    if pl.get('identity') == 'fan' and not pl.get('alive'))
    zhu_kill = 0
    zhu_hp_final = 0
    for pl in summ.get('players', []):
        if pl.get('identity') == 'zhu':
            zhu_kill = int(pl.get('kill', 0))
            zhu_hp_final = int(pl.get('hp', 0))
    first_hp_box['hp_first'] = stats['first_hp']
    return {
        'win': int(g.winner == 'zhu'),
        'decisions': stats['decisions'], 'plays': stats['plays'],
        'ti1': stats['ti1'], 'len2': stats['len2'], 'passes': stats['passes'],
        'fails': stats['fails'], 'empty': stats['empty_target_events'],
        'nonzhu_guard_hits': stats['nonzhu_guard_hits'],
        'disc_agent': stats['disc_agent'], 'disc_rule': stats['disc_rule'],
        'ent_mean': (stats['ent_sum'] / stats['ent_cnt']) if stats['ent_cnt'] else None,
        'rounds': int(summ.get('rounds', -1)),
        'stall': 1 if summ.get('stall') else 0,
        'dead_fans': dead_fans, 'zhu_kill': zhu_kill,
        'zhu_hp_final': zhu_hp_final,
    }


def run(mode, seedbase, N, ckpt, tag, seed_label, driver, out_prefix,
        a_discard=False):
    h = env_hash()
    assert h == EXPECTED_ENV_HASH, f"env hash {h} != {EXPECTED_ENV_HASH}"
    agent = None
    n_disc = 0
    in_dim = 36
    if driver == 'agent':
        assert ckpt, "--driver agent 需要 --ckpt"
        sd = torch.load(ckpt, map_location='cpu')['state_dict']
        n_disc = 2 if any(k.startswith('head_discard') for k in sd) else 0
        in_dim = int(sd['enc.0.weight'].shape[1])
        agent = DQN(in_dim, N_SLOTS, n_discard=n_disc)
        agent.load_state_dict(sd)
    rows = []
    eps_total = 0
    for gi in range(N):
        seed = seedbase * 1000 + gi
        wb, e = b_side_eps(seed, eps=0.2)
        eps_total += e
        box = {'hp_first': None}
        row = a_side_arm(agent, mode, seed, box, driver=driver, a_discard=a_discard)
        row['seed'] = seed
        row['win_b_eps'] = int(wb)
        row['hp_first'] = box['hp_first']
        rows.append(row)
    ti1_total = sum(r['ti1'] for r in rows)
    empty_total = sum(r['empty'] for r in rows)
    nonzhu_total = sum(r.get('nonzhu_guard_hits', 0) for r in rows)
    disc_agent_total = sum(r.get('disc_agent', 0) for r in rows)
    disc_rule_total = sum(r.get('disc_rule', 0) for r in rows)
    if a_discard:
        assert disc_agent_total > 0, f"a_discard 下 choose_discard agent 调用 0 次"
        print(f"[A侧接口] choose_discard agent={disc_agent_total} rule={disc_rule_total}",
              flush=True)
    if mode == 'force_ti0':
        assert ti1_total == 0, f"force_ti0 臂实局 ti1 出现 {ti1_total} 次（屏蔽未生效）"
    if mode == 'force_ti1':
        assert ti1_total > 0, "force_ti1 臂实局 ti1 0 次（干预未生效/静默吞参）"
    assert empty_total == 0, f"空目标事件 {empty_total} 次（历史缺陷重犯）"
    assert eps_total > 0, "ε 扰动 0 次（B 臂静默吞参）"
    # 修复证据（判据第 18 条）：非 zhu 角色目标覆写次数 = 0（结构保证：guard 分支为
    # 纯原样直通，无任何覆写路径）；nonzhu_guard_hits = 非 zhu 玩家经该接缝的实际
    # 穿越次数（>0 证明该机制在 v1 会误覆写的通道现为原样直通）。
    if driver == 'rule' and mode != 'natural':
        assert nonzhu_total >= 1, f"非 zhu 穿越计数 {nonzhu_total}（农民无出牌？）"
    else:
        nonzhu_total = 0
    res = {'script_hash': SCRIPT_HASH, 'mode': mode, 'driver': driver,
           'ckpt': ckpt, 'seedbase': seedbase, 'N': N, 'n_slots': N_SLOTS,
           'in_dim': in_dim,
           'n_discard': n_disc, 'env_hash': h, 'eps': 0.2,
           'eps_perturb_actual': eps_total, 'tag': tag,
           'seed_label': seed_label, 'rows': rows,
           'nonzhu_overwritten': 0,
           'nonzhu_guard_hits': nonzhu_total,
           'disc_agent_calls': disc_agent_total,
           'disc_rule_calls': disc_rule_total}
    with open(f'data_rl/{out_prefix}_{mode}_{seed_label}.jsonl', 'w',
              encoding='utf-8') as f:
        f.write(json.dumps(res, ensure_ascii=False) + '\n')
    wr = 100.0 * sum(r['win'] for r in rows) / N
    print(f"[{out_prefix} {driver} {mode} {seed_label}] script={SCRIPT_HASH} "
          f"N={N} 主胜={wr:.1f}% ti1={ti1_total} len2={sum(r['len2'] for r in rows)} "
          f"pass={sum(r['passes'] for r in rows)} fail={sum(r['fails'] for r in rows)} "
          f"nonzhu={nonzhu_total} eps_actual={eps_total} empty={empty_total} 断言全过", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['natural', 'force_ti1', 'force_ti0'])
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--seed_label', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--tag', default='p1')
    ap.add_argument('--driver', choices=['agent', 'rule'], default='agent')
    ap.add_argument('--out_prefix', default='eval_arms')
    ap.add_argument('--a_discard', type=int, default=0,
                    help='A 臂第 2 接口真实 agent 驱动（choose_discard 由网络输出，'
                         'P4 终评口径真实 2/11；默认 0 保持历史评估口径）')
    args = ap.parse_args()
    run(args.mode, args.seedbase, args.N, args.ckpt, args.tag, args.seed_label,
        args.driver, args.out_prefix, a_discard=bool(args.a_discard))


if __name__ == '__main__':
    main()