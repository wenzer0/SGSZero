# -*- coding: utf-8 -*-
"""M1 主线筛选：wuxie 反事实信号 d（零训练，R9'' 协议复用）。

接口：wuxie(game, p, ev) —— 无懈可击，bool（打/不打）。
切入点：规则 AI 被问 wuxie 且 手牌有「无懈可击」时（有效决策点）。
对照：A = 老师真实决定（规则 AI 输出，打=True/不打=False）
      B = 翻转（同一状态下反向决定，抓手牌一张无懈打出/取消）
各自 fresh deepcopy 模板世界，执行后 rollout H=20，记录 (hp差, 手牌价值, winner)。
沿用 hp+w 方向定死（越大越差）、winner 三态、跨运行换状态集复现。

用法: python src/train/diag_wuxie_signal.py --games 200 --H 20
"""
import argparse
import copy
import math
import os
import random
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def val_of(c):
    nm = c.get('name') if isinstance(c, dict) else getattr(c, 'name', None)
    if nm in ('shan', 'tao', 'wuxie'):
        return 3
    if nm in ('sha', 'wuzhong', 'juedou', 'nanman', 'wanjian',
              'guohe', 'shunshou', 'taoyuan'):
        return 2
    return 1


def run_world(template, pname, act, H_rng_seed, H):
    """模板 fresh deepcopy → 执行 wuxie act（True=打/False=不打）→ rollout H 回合。
    act True 时从响应方手牌取一张无懈打出（响应该锦囊事件）。
    rollout 复用 R9'' 的方式：执行动作后从当前 phase 继续跑 H*3 步 run_player_phase。
    返回 (hp0-hp_cur, hand_val, winner)。
    """
    from engine.ai import RuleAI
    g2 = copy.deepcopy(template)
    # 手动执行：检出响应方
    p2 = next(x for x in g2.players if x.name == pname)
    # 简化：wuxie 动作 = 打出一张无懈（改手牌）——完整事件注入复杂，此处用
    # 「手牌增删」近似：True 则移除一张无懈并视为已响应（消耗资源），False 不动。
    # 注意：这是近似——真实 wuxie 会 cancel 锦囊。本诊断测「有无懈时要不要交」的
    # 边际价值，用资源消耗 + 后续随机掷点近似。
    if act:
        c = next((x for x in p2.hand if x.name == 'wuxie'), None)
        if c is not None:
            p2.hand.remove(c)
            g2.discard.append(c)
            g2.lost_hand_card(p2)
    g2.strat = RuleAI(rng=random.Random(H_rng_seed))
    hp0 = p2.hp
    try:
        cur = g2.current or next(x for x in g2.players if x.seat == 0)
        # 从当前玩家继续（省去 phase 推进细粒度，直接跑整回合）
        for _step in range(H * 3):
            if g2.over:
                break
            g2.current = cur
            g2.run_player_phase(cur)
            if g2.over:
                break
            cur = g2.next_player(cur)
    except Exception:
        pass
    cur_hp = p2.hp if p2.alive else 0
    hand_val = sum(val_of(c) for c in p2.hand) if p2.alive else 0
    return (hp0 - cur_hp, hand_val, g2.winner)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--H', type=int, default=20)
    # 状态集偏移：跨运行换 seed 集复现（R9'' 协议）
    ap.add_argument('--state-off', type=int, default=0)
    ap.add_argument('--seed-base', type=int, default=11000)
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = 'cpu'
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch_load = __import__('torch').load(
        os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'), map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()

    trials = []     # (resA, resA2, resB) 每项 (hp, hv, winner)
    dbg = [0, 0]    # collect / effective
    for gi in range(args.games):
        rng = random.Random(args.seed_base + args.state_off + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(qnet, tok, vocab, ReplayBuffer(8), dev, tau=0.0, n_step=3)
        agent.opp = base
        agent.m1a_on = True
        agent.m1a_respond_on = False
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        collect = {'snap': None, 'act': None, 'pname': None}
        orig_wx = base.wuxie

        def wx(game, p, ev):
            dbg[0] += 1
            has = any(c.name == 'wuxie' for c in p.hand) and ev.get('card') is not None
            if has:
                # 有效决策点：深拷贝模板（摘 strat 防递归）
                _saved = game.strat
                game.strat = None
                try:
                    tmpl = copy.deepcopy(game)
                finally:
                    game.strat = _saved
                collect['snap'] = tmpl
                collect['pname'] = p.name
            r = orig_wx(game, p, ev)
            collect['act'] = bool(r)   # 老师真实决定（A）
            dbg[1] += int(has)
            return r

        base.wuxie = wx
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        if collect['snap'] is None:
            continue
        tmpl, pname, actA = collect['snap'], collect['pname'], collect['act']
        seed_base = random.Random(gi * 131 + args.state_off).randrange(10 ** 9)
        resA = run_world(tmpl, pname, actA, seed_base, args.H)
        resA2 = run_world(tmpl, pname, actA, seed_base, args.H)
        resB = run_world(tmpl, pname, not actA, seed_base + 1, args.H)
        trials.append((resA, resA2, resB))
        if len(trials) >= args.max_state if hasattr(args, 'max_state') else False:
            break
    # 默认不限制 trials 数，按 games 跑满
    n = len(trials)
    print(f"[dbg] collect={dbg[0]} effective={dbg[1]} trials={n}")

    def metric(r):
        hp, hv, w = r
        return +hp - 0.3 * hv + (1.0 if w == 'fan' else 0.0)   # 越大越差

    def metric_win(r):
        hp, _hv, w = r
        return +hp + (1.0 if w == 'fan' else 0.0)

    def pool_d(xs, ys):
        mx, my = statistics.mean(xs), statistics.mean(ys)
        vx, vy = statistics.variance(xs), statistics.variance(ys)
        sp = math.sqrt((vx + vy) / 2)
        return (mx - my) / sp if sp > 0 else 0.0

    xsA = [metric(r[0]) for r in trials]
    xsA2 = [metric(r[1]) for r in trials]
    xsB = [metric(r[2]) for r in trials]
    winA = [metric_win(r[0]) for r in trials]
    winB = [metric_win(r[2]) for r in trials]
    dAB = pool_d(xsA, xsB)
    win_AB = pool_d(winA, winB)

    def pair_diff(xs, ys):
        ds = [a - b for a, b in zip(xs, ys)]
        md = statistics.mean(ds)
        se = statistics.stdev(ds) / math.sqrt(len(ds)) if len(ds) > 1 else 0.0
        return md, md - 1.96 * se, md + 1.96 * se

    rep_ok = sum(1 for r in trials
                 if r[0][0] == r[1][0] and r[0][1] == r[1][1] and r[0][2] == r[1][2])
    rep_rate = rep_ok / max(1, n)
    mAB, loAB, hiAB = pair_diff(xsA, xsB)
    wAB, wlo, whi = pair_diff(winA, winB)

    none_pct = 100.0 * sum(1 for r in trials if r[0][2] is None) / max(1, n)
    print(f"wuxie 反事实信号（{n} 有效决策点, H={args.H}）")
    print(f"① 效应量 d: A vs B(翻转) = {dAB:+.3f}（metric 越大=越差；负=A 更好）")
    print(f"   主判据分量 hp+w: A vs B = {win_AB:+.3f}")
    print(f"② A 复现一致率（hp+hv+winner 全比）: {100*rep_rate:.0f}% ({rep_ok}/{n})")
    print(f"③ 配对差 A-B: {mAB:+.3f} (CI [{loAB:+.3f},{hiAB:+.3f}])"
          f" | hp+w: {wAB:+.3f} (CI [{wlo:+.3f},{whi:+.3f}])")
    print(f"   winner None 占比 {none_pct:.0f}%")
    # 判读（机械核对式，不输出方向动作建议）
    if rep_rate > 0.8 and none_pct <= 20:
        if whi < 0:
            print(f"→ 状态: 验收通过 | A-B hp+w 方向显著(A 更好, d={win_AB:+.3f} CI[{wlo:+.3f},{whi:+.3f}])")
        elif wlo > 0:
            print(f"→ 状态: 验收通过 | A-B hp+w 方向显著(A 更差, d={win_AB:+.3f} CI[{wlo:+.3f},{whi:+.3f}])")
        else:
            print(f"→ 状态: 验收通过 | A-B hp+w 方向不显著(CI 跨 0, d={win_AB:+.3f})")
    else:
        print(f"→ 状态: 前置验收未过（复现率 {100*rep_rate:.0f}% / None {none_pct:.0f}%）")


if __name__ == '__main__':
    main()