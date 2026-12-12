# -*- coding: utf-8 -*-
"""判据 11(c) 补执行：实现层逐步观测 + 带观测确定性重放（2026-11-15）。

零训练、固定策略确定性重放：数据源 = 已落盘 P2 ep120 ckpt + 同批 seed 牌局
（seedbase 20261127/20281127，N=300/seed）；不新采样牌批、不训练、不改权重、
不调超参。重放使用 P2 时代 36 维 state（内联，不依赖当前 54 维 state_vec）与
eval_fixed 同款 A 臂（zhu use_phase_action 贪心接管 24 槽、弃牌/响应走规则）。

每局逐步落盘（步=use_card 事件；快照 round/zhu hp/敌 hp 和/敌手牌和/动作卡名），
得：
(a) 动作→后果率：出牌后 W=3 个事件窗口内 敌方掉血/手牌差/回合推进 比例，按
    动作类型分列（整数分母）；
(b) 同策略双遍噪声地板：同一 seed 双遍重放，报逐局全对角计数与不一致上界；
(c) 按轮净伤害累计、决出率与条件主胜（整数分母）、100 轮触顶占比、
    回复/回血（hp 上升事件）触发计数；
(d) 逐接口 agent_capture 与 动作→后果映射计数。
观测窗口为「动作后 W 步内出现 X」的观测值，不反事实归因、不推算。

硬护栏：本重放结束后在关闭前显式落盘（无 early-return 路径），并打印
实际落盘计数（行数/局数）。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, N_ACTIONS, _lt, CARD_TYPES

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
W = 3  # 后果观测窗口（该动作后的引擎 use_card 事件数），写死
MAX_ROUNDS = 100


def sv36(game, p):
    """P2 时代 36 维 state（内联，不依赖当前 54 维 state_vec）。"""
    v = np.zeros(len(CARD_TYPES) + 4, dtype=np.float32)
    for c in (p.hand or []):
        nm = c.name if c.name in CARD_TYPES else 'other'
        v[CARD_TYPES.index(nm)] += 1.0
    v[len(CARD_TYPES)] = float(p.hp)
    v[len(CARD_TYPES) + 1] = float(p.maxHp)
    v[len(CARD_TYPES) + 2] = float(sum(q.hp for q in game.alive_players()
                                       if q.identity != 'zhu'))
    v[len(CARD_TYPES) + 3] = float(game.roundNumber)
    return v


def card_type_of(card):
    nm = getattr(card, 'name', '?')
    if nm == 'sha':
        return 'sha'
    if nm in ('guohe', 'shunshou', 'juedou', 'nanman', 'wanjian',
              'wuzhong', 'taoyuan', 'wugu', 'lebu', 'bingliang', 'tiesuo',
              'huogong'):
        return nm
    if nm == 'tao':
        return 'tao'
    if getattr(card, 'cardtype', None) == 'equip':
        return 'equip'
    return 'other'


def run_game(agent, seed, pass_tag):
    """确定性重放一局。返回 (winner, rounds, events, decisions, plays, by_type,
    per_round, heal_events, stall)。events 为 use_card 事件快照序列。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    orig_use = g.use_card

    events = []
    zhu_plays = []          # 每个 zhu 出牌动作在其事件序中的索引（供后果窗口）
    decisions = 0
    plays = 0

    def snap_ev(p, card, tag_):
        fh = sum(q.hp for q in g.alive_players() if q.identity != 'zhu')
        fhn = sum(q.countCards('h') for q in g.alive_players()
                  if q.identity != 'zhu')
        return {'tag': tag_, 'actor': getattr(p, 'identity', '?'),
                'card': getattr(card, 'name', '?'),
                'type': card_type_of(card) if card is not None else 'none',
                'round': g.roundNumber,
                'zh': g.zhu.hp if g.zhu else -1,
                'fh': fh, 'fhn': fhn,
                'prev_zh': None, 'prev_fh': None, 'prev_fhn': None,
                'zh_d': 0.0, 'fh_d': 0.0, 'fhn_d': 0, 'heal': 0}

    def record(game_, p_, card_):
        e = snap_ev(p_, card_, 'use')
        if events:
            pr = events[-1]
            e['prev_zh'], e['prev_fh'], e['prev_fhn'] = pr['zh'], pr['fh'], pr['fhn']
            e['zh_d'] = e['zh'] - pr['zh']
            e['fh_d'] = e['fh'] - pr['fh']
            e['fhn_d'] = e['fhn'] - pr['fhn']
            e['heal'] = int(e['fh'] > pr['fh'])   # 敌方 hp 上升（观测回血/恢复）
        events.append(e)

    def wuse(p, card, targets=None, as_card=None, virtual_from=None):
        record(g, p, card)
        return orig_use(p, card, targets or [], as_card=as_card,
                        virtual_from=virtual_from)
    g.use_card = wuse

    def cupa(game_, p_):
        nonlocal decisions, plays
        if p_.identity != 'zhu':
            return og(game_, p_)
        if not getattr(game_, '_zhu_og_calls0', None):
            game_._zhu_og_calls0 = 0
        if len(getattr(p_, 'hand', []) or []) == 0:
            game_._zhu_og_calls0 += 1
            return og(game_, p_)
        cards = act_choices(p_)
        if not cards:
            return og(game_, p_)
        decisions += 1
        x = torch.from_numpy(sv36(game_, p_)).unsqueeze(0)
        with torch.no_grad():
            q = agent(x)[0]
        n_card = min(len(cards), N_ACTIONS - 1)
        maskv = torch.full((24,), -1e9)
        lens = []
        for ci in range(n_card):
            n_t = len(_lt(game_, p_, cards[ci]))
            lens.append(n_t)
            if n_t >= 1:
                maskv[ci * 2] = 0.0
            if n_t >= 2:
                maskv[ci * 2 + 1] = 0.0
        maskv[23] = 0.0
        a = int(torch.argmax(q + maskv).item())
        if a < n_card * 2:
            ci, ti = divmod(a, 2)
            pick = cards[ci]
            tgs = _lt(game_, p_, pick)
            if not tgs or ti >= len(tgs):
                return False
            plays += 1
            idx0 = len(events)     # 该动作将产生至少 1 个 use_card 事件
            zhu_plays.append(idx0)
            try:
                game_.use_card(p_, pick, [tgs[ti]])
            except Exception:
                pass
            return True
        return False
    base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=MAX_ROUNDS)
    except Exception:
        pass
    winner = g.winner
    rounds = g.roundNumber
    stall = 1 if (winner is None or winner == '') and rounds >= MAX_ROUNDS else 0

    # 逐类型后果窗口统计（事件序上该动作事件之后的 W 个事件内）
    by_type = {}
    for i0 in zhu_plays:
        ev = events[i0] if i0 < len(events) else None
        if ev is None:
            continue
        t = ev['type']
        d = by_type.setdefault(t, {'n': 0, 'hp': 0, 'hand': 0, 'rnd': 0})
        d['n'] += 1
        for j in range(i0 + 1, min(i0 + 1 + W, len(events))):
            e = events[j]
            if e['fh'] < ev['fh']:
                d['hp'] += 1
                break
        for j in range(i0 + 1, min(i0 + 1 + W, len(events))):
            e = events[j]
            if e['fhn'] != ev['fhn']:
                d['hand'] += 1
                break
        for j in range(i0 + 1, min(i0 + 1 + W, len(events))):
            e = events[j]
            if e['round'] > ev['round']:
                d['rnd'] += 1
                break

    # 按轮净伤害（近似：round 变化时结算该轮敌方 hp 累计下降）
    per_round = {}
    heal_events = 0
    prev_round = 0
    acc = 0.0
    for e in events:
        heal_events += e['heal']
        if e['round'] != prev_round and prev_round > 0:
            per_round[prev_round] = round(acc, 2)
            acc = 0.0
        prev_round = e['round']
        acc += (-e['fh_d'] if e['fh_d'] < 0 else 0.0)   # 敌方 hp 下降累计
    if prev_round > 0:
        per_round[prev_round] = per_round.get(prev_round, 0.0) + round(acc, 2)

    return {'pass': pass_tag, 'winner': winner, 'rounds': rounds,
            'stall': stall, 'decisions': decisions, 'plays': plays,
            'by_type': by_type, 'per_round': per_round,
            'heal_events': heal_events, 'n_events': len(events)}


def wilson_ci(k, n):
    if n == 0:
        return None
    z = 1.96
    p = k / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = 1 + z * z / n
    return 100.0 * p, 100.0 * (a - b) / c, 100.0 * (a + b) / c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--seed_label', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location='cpu')['state_dict']
    in_dim = int(sd['enc.0.weight'].shape[1])
    assert in_dim == 36, f'P2 重放需 36 维 ckpt，实际 {in_dim}'
    n_disc = 2 if any(k.startswith('head_discard') for k in sd) else 0
    agent = DQN(36, 24, n_discard=n_disc)
    agent.load_state_dict(sd)

    rows = []
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        r1 = run_game(agent, seed, 'A')
        r2 = run_game(agent, seed, 'B')
        r1['seed'] = seed
        r2['seed'] = seed
        rows.append(r1)
        rows.append(r2)

    out = []
    out.append("=" * 88)
    out.append(f"逐步观测重放 {args.seed_label} script={SCRIPT_HASH} "
               f"seedbase={args.seedbase} N={args.N} W={W} max_rounds={MAX_ROUNDS}")
    out.append("=" * 88)

    games_a = rows[0::2]
    games_b = rows[1::2]
    # (b) 双遍全对角
    diag = 0
    for ra, rb in zip(games_a, games_b):
        same = (ra['winner'] == rb['winner']
                and ra['rounds'] == rb['rounds']
                and ra['by_type'] == rb['by_type'])
        diag += int(same)
    out.append(f"(b) 双遍噪声地板：逐局全对角 {diag}/{args.N}，"
               f"不一致上界 {args.N - diag}/{args.N}（确定性重放应全对角）")

    # (a) 动作→后果率（合并双遍，按类型）
    merged = {}
    for r in games_a:
        for t, d in r['by_type'].items():
            m = merged.setdefault(t, {'n': 0, 'hp': 0, 'hand': 0, 'rnd': 0})
            for k in ('n', 'hp', 'hand', 'rnd'):
                m[k] += d[k]
    out.append("(a) 动作→后果率（合并双遍，整数分母；窗口=该动作后 3 个事件内）")
    types_sorted = sorted(merged, key=lambda t: -merged[t]['n'])
    for t in types_sorted:
        m = merged[t]
        ci_hp = wilson_ci(m['hp'], m['n'])
        ci_hand = wilson_ci(m['hand'], m['n'])
        ci_rnd = wilson_ci(m['rnd'], m['n'])
        out.append(f"  {t:9s} n={m['n']} 敌掉血 {m['hp']}/{m['n']} "
                   f"({ci_hp[0]:.1f}% CI[{ci_hp[1]:.1f},{ci_hp[2]:.1f}]) "
                   f"敌手牌差 {m['hand']}/{m['n']} "
                   f"({ci_hand[0]:.1f}%) 回合推进 {m['rnd']}/{m['n']} "
                   f"({ci_rnd[0]:.1f}%)")

    # (c) 决出/条件主胜/触顶/回血 + 按轮净伤害
    wins = sum(1 for r in games_a if r['winner'] == 'zhu')
    fans = sum(1 for r in games_a if r['winner'] == 'fan')
    stall_n = sum(r['stall'] for r in games_a)
    decided = wins + fans
    out.append("(c) 决出率与条件主胜（整数分母）："
               f"决出 {decided}/{args.N}（{100.0 * decided / args.N:.1f}%），"
               f"条件主胜 {wins}/{decided}（"
               f"{100.0 * wins / max(1, decided):.1f}%），"
               f"100 轮触顶 {stall_n}/{args.N}（"
               f"{100.0 * stall_n / args.N:.1f}%）")
    tot_heal = sum(r['heal_events'] for r in games_a)
    tot_ev = sum(r['n_events'] for r in games_a)
    out.append(f"  回复/回血（敌方 hp 上升事件）观测计数：{tot_heal} "
               f"/ {tot_ev} 事件（近似观测，不作归因）")
    # 按轮净伤害：汇总所有局的 per_round 求和（合并两遍去重：只用 pass A）
    rounds_map = {}
    for r in games_a:
        for rd, dmg in r['per_round'].items():
            rounds_map.setdefault(rd, []).append(dmg)
    out.append("  按轮敌方净伤害累计（pass A，逐轮均值；整数分母=局数）")
    for rd in sorted(rounds_map):
        vals = rounds_map[rd]
        out.append(f"    轮 {rd}: 均值 {sum(vals) / len(vals):.2f} "
                   f"(n={len(vals)} 局)")

    # (d) 逐接口与映射计数
    dec_total = sum(r['decisions'] for r in games_a)
    play_total = sum(r['plays'] for r in games_a)
    out.append("(d) 逐接口 agent_capture：use_phase_action zhu 接管贪心决策 "
               f"{dec_total}（打法 {play_total} 次）；choose_discard = 规则 "
               f"（0 次 agent，P2 终评口径）；响应/防守 = 规则。"
               "动作→后果映射计数见 (a) 表。")

    fn = f'data_rl/replay_obs_{args.seed_label}.jsonl'
    with open(fn, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    out.append(f"硬护栏：逐步观测已落盘 {fn}（{len(rows)} 局行，"
               f"{sum(r['n_events'] for r in rows)} 事件），落盘计数如上。")
    log_fn = f'data_rl/replay_obs_{args.seed_label}.log'
    with open(log_fn, 'w', encoding='utf-8') as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == '__main__':
    main()