# -*- coding: utf-8 -*-
"""R9 反事实信号可行性验证（零训练，~半天）。

问题：单次弃牌的不同选法，在本环境下能否产生可分辨、可复现的后续差异？

方法：拦截真实游戏弃牌决策点（hand 未移除时，同一状态），构造 3 集合：
  A = 当前策略实际弃的（warm start 头 top-num）
  B = A 最贵一张换成保留槽最便宜一张（反向选择）
  C = 等大小随机
各自 deepcopy（摘 strat 防递归，沿用 eval_lookahead_paired.py L131 纪律）→
副本手动执行弃牌 → 从 phaseJieshu 起跑 H 回合 → 记录 地主HP差/手牌价值/胜负。

报三个数：
  ① 集合间结果差异效应量 d（Cohen's d：AB/AC 均值差/池化标准差）
  ② 同 seed 重复两次一致率（A 副本 rollout 完全一致 = rng 隔离生效）
  ③ A 是否显著优于 B / C（配对均值差 + CI）

判据（先写死）：
  d > 0.3 且一致率 > 80% → 动作条件信号存在 → R10 才谈 pairwise/per-slot
  d < 0.1 或一致率 < 60% → 单次弃牌影响被噪声淹没 → 换基准/上规模有据
  中间带 → 加 H 或加样本

用法: python src/train/diag_counterfactual_signal.py --games 60 --max-state 200 --H 10
"""
import argparse
import copy
import math
import os
import random
import statistics
import sys

import torch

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


def run_rollout_world(template, pname, pick_ent, H_rng_seed, H, _dbg_removed=None):
    """从纯净模板 fresh deepcopy（模板 rng 永不被消耗）→ 弃牌 → rollout。
    返回 (地主 HP 差=自己受伤为正, 地主手牌价值, 终局胜负|None)。"""
    from engine.ai import RuleAI
    g2 = copy.deepcopy(template)          # 每次 fresh，模板不可变 → A/A2/B/C 隔离
    p2 = next(x for x in g2.players if x.name == pname)
    _removed_n = 0
    for tri in pick_ent:
        c = next((x for x in p2.hand
                  if x.name == tri[0] and getattr(x, 'number', None) == tri[1]
                  and x.suit == tri[2]), None)
        if c is not None:
            p2.hand.remove(c)
            g2.discard.append(c)
            g2.lost_hand_card(p2)
            _removed_n += 1
    if _dbg_removed is not None:
        _dbg_removed[0] = _removed_n
    g2.strat = RuleAI(rng=random.Random(H_rng_seed))
    hp0 = p2.hp
    try:
        g2.do_jieshu_phase(p2)
        cur = g2.next_player(p2)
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
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--max-state', type=int, default=200)
    ap.add_argument('--H', type=int, default=10)
    ap.add_argument('--ckpt-v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--head-orig', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc, DECISION)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = 'cpu'
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt_v6, map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    ex = torch.load(args.head_orig, map_location='cpu')
    sd = qnet.state_dict()
    for k, v in ex.items():
        if k in sd and v.shape == sd[k].shape:
            sd[k].copy_(v)
    qnet.eval()

    trials = []
    dbg_collect = 0
    dbg_snap = 0
    for gi in range(args.games):
        rng = random.Random(9000 + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(qnet, tok, vocab, ReplayBuffer(8), dev, tau=0.0, n_step=3)
        agent.opp = base
        agent.m1a_on = True
        agent.m1a_respond_on = False
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        collect = {'snap': None}
        orig_cd = agent.choose_discard

        def cd(game, p, num, area='h', prompt=''):
            nonlocal dbg_collect, dbg_snap
            dbg_collect += 1
            if p.identity != 'zhu':
                return orig_cd(game, p, num, area, prompt)
            rec = _snapshot(game, p)
            st = rec['state']
            hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                            str(c.get('suit') or ''),
                                                            str(c.get('name'))))
            e = _enc(rec, tok, vocab, dev)
            if e is not None and len(hand_sorted) >= 3 and num >= 1:
                t, m, hp = e
                hp_abs = hp[0]
                n_h = min(len(hand_sorted), int((hp_abs >= 0).sum()))
                if n_h >= 3 and num <= n_h:
                    _saved = game.strat
                    game.strat = None
                    try:
                        g2 = copy.deepcopy(game)
                    finally:
                        game.strat = _saved
                    collect['snap'] = (g2, p.name, hand_sorted[:n_h], int(num))  # g2 = 纯净模板
                    dbg_snap += 1
            return orig_cd(game, p, num, area, prompt)

        agent.choose_discard = cd
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        if collect['snap'] is None:
            continue
        tmpl, pname, hand_sorted, num = collect['snap']
        n_h = len(hand_sorted)
        tmpl_r = _snapshot(tmpl, next(x for x in tmpl.players if x.name == pname))
        # A：策略实际弃（warm start 头 top-num，用模板快照算 qnet）——用模板状态编码
        tmpl_p = next(x for x in tmpl.players if x.name == pname)
        rec2 = _snapshot(tmpl, tmpl_p)
        e2 = _enc(rec2, tok, vocab, dev)
        if e2 is None:
            continue
        t, m, hp = e2
        hp_abs = hp[0]
        with torch.no_grad():
            cm = (hp_abs[:n_h] >= -1).long()
            q = qnet(t, m, hp_abs[:n_h].unsqueeze(0),
                     cm.unsqueeze(0), decision_type=torch.tensor([DECISION['discard']]))[0][:n_h]
        pickA = torch.argsort(q, descending=True).tolist()[:num]
        # B：A 最贵一张换成保留槽最便宜一张
        vals_h = [val_of(h) for h in hand_sorted]
        pickB = list(pickA)
        if len(pickB) < n_h:
            price_in = max(range(n_h), key=lambda i: vals_h[i] if i in pickB else -1)
            keep_slots = [i for i in range(n_h) if i not in pickB]
            cheap_in_keep = min(keep_slots, key=lambda i: vals_h[i])
            if price_in in pickB:
                pickB.remove(price_in)
                pickB.append(cheap_in_keep)
        # C：随机等大小——R9'' 固定 seed（gi 派生独立 RNG），跨运行不漂移
        _crng = random.Random(gi * 777 + 13)
        pickC = _crng.sample(range(n_h), num)

        def ents(pick):
            return [(hand_sorted[i]['name'], hand_sorted[i].get('number'),
                     hand_sorted[i].get('suit')) for i in pick]

        # B'：全部反向（等力度扰动）——弃「规则判定最该留的 num 张」，与 A 完全互补
        keep_slots_all = [i for i in range(n_h) if i not in pickA]
        pickBp = (keep_slots_all[:num] if len(keep_slots_all) >= num
                  else sorted(range(n_h), key=lambda i: vals_h[i], reverse=True)[:num])
        seed_base = random.Random(gi * 100).randrange(10 ** 9)
        ra = [0]; rb = [0]; rc = [0]; rbp = [0]
        resA = run_rollout_world(tmpl, pname, ents(pickA), seed_base, args.H, ra)
        resA2 = run_rollout_world(tmpl, pname, ents(pickA), seed_base, args.H)
        resB = run_rollout_world(tmpl, pname, ents(pickB), seed_base + 1, args.H, rb)
        resBp = run_rollout_world(tmpl, pname, ents(pickBp), seed_base + 3, args.H, rbp)
        resC = run_rollout_world(tmpl, pname, ents(pickC), seed_base + 2, args.H, rc)
        if len(trials) < 5:
            print(f"[dbg] gi={gi} n_h={n_h} num={num} pickA={pickA} pickB={pickB} "
                  f"pickBp={pickBp} pickC={pickC} removed A={ra[0]} B={rb[0]} Bp={rbp[0]} C={rc[0]}",
                  flush=True)
        trials.append((resA, resA2, resB, resBp, resC))
        if len(trials) >= args.max_state:
            break

    n = len(trials)
    print(f"[dbg] collect={dbg_collect} snap={dbg_snap} trials={n}")
    print(f"反事实状态 {n}（H={args.H}）", flush=True)
    if n < 30:
        print("样本不足，判据不稳定（<30），结果仅提示")

    def pool_d(xs, ys):
        mx, my = statistics.mean(xs), statistics.mean(ys)
        vx, vy = statistics.variance(xs), statistics.variance(ys)
        sp = math.sqrt((vx + vy) / 2)
        return (mx - my) / sp if sp > 0 else 0.0

    # R9' 改写（用户五节修正）：
    #  ① 方向统一：hp（掉血）、w=='fan'（地主输）越大越差 → 正系数；
    #     hv（剩余手牌价值）越大越好 → 负系数。
    #     定死「metric 越大越差」：metric = +hp - 0.3*hv + (1 if w=='fan')
    #     A 臂好 → metric 应更小；验证: A hp 1.02<B' 1.16, A fan 48<B' 51 → A metric 必须更小。
    #  ② rep 覆盖三分量（hp/hv/winner 全比）；③ 三分量分报 + winner 三态；
    #  ④ 主判据只用 hp+w（胜负分量），hv 单列对照（账面量非因果，防循环论证）；
    #  ⑤ 补 B' 全反向等力度对照。
    def metric(r):
        hp, hv, w = r
        return +hp - 0.3 * hv + (1.0 if w == 'fan' else 0.0)   # 越大越差

    def metric_win(r):
        hp, _hv, w = r
        return +hp + (1.0 if w == 'fan' else 0.0)              # 主判据：只用 hp+w（越大越差）

    def comp(cid):
        # cid: 0=A 1=A2 2=B 3=B' 4=C
        return [metric(r[cid]) for r in trials]

    def comp_win(cid):
        return [metric_win(r[cid]) for r in trials]

    xsA = comp(0); xsA2 = comp(1); xsB = comp(2); xsBp = comp(3); xsC = comp(4)
    winA = comp_win(0); winB = comp_win(2); winBp = comp_win(3); winC = comp_win(4)
    dAB = pool_d(xsA, xsB)
    dABp = pool_d(xsA, xsBp)
    dAC = pool_d(xsA, xsC)
    winAB = pool_d(winA, winB)
    winABp = pool_d(winA, winBp)
    winAC = pool_d(winA, winC)
    # ② rep 覆盖三分量
    rep_ok = sum(1 for r in trials
                 if r[0][0] == r[1][0] and r[0][1] == r[1][1] and r[0][2] == r[1][2])
    rep_rate = rep_ok / max(1, n)

    def pair_diff(xs, ys):
        ds = [x - y for x, y in zip(xs, ys)]
        md = statistics.mean(ds)
        se = statistics.stdev(ds) / math.sqrt(len(ds)) if len(ds) > 1 else 0.0
        return md, md - 1.96 * se, md + 1.96 * se

    md_AB, lo_AB, hi_AB = pair_diff(xsA, xsB)
    md_ABp, lo_ABp, hi_ABp = pair_diff(xsA, xsBp)
    md_AC, lo_AC, hi_AC = pair_diff(xsA, xsC)
    mwA_, loA_, hiA_ = pair_diff(winA, winBp)
    mwAC, loAC, hiAC = pair_diff(winA, winC)

    # ③ 三分量分报 + winner 三态（r[i] = (hp, hv, w)）
    def comp_raw(cid):
        return [r[cid] for r in trials]

    def stat3(tag, cid):
        rs = comp_raw(cid)
        rhp = [x[0] for x in rs]; rhv = [x[1] for x in rs]
        wc = {'zhu': 0, 'fan': 0, 'None': 0}
        for x in rs:
            wc['zhu' if x[2] == 'zhu' else 'fan' if x[2] == 'fan' else 'None'] += 1
        wr = {k: 100.0 * v / max(1, n) for k, v in wc.items()}
        print(f"  [{tag}] hp 均值 {statistics.mean(rhp):+.2f} | hv 均值 {statistics.mean(rhv):.2f} "
              f"| 胜负 zhu {wr['zhu']:.0f}% fan {wr['fan']:.0f}% None {wr['None']:.0f}%",
              flush=True)

    print(f"① 效应量 d（metric 越大=越差）: A vs B = {dAB:+.3f} | "
          f"A vs B' = {dABp:+.3f} | A vs C = {dAC:+.3f}  (负 = A 更小 = A 更好)")
    print(f"   主判据分量（仅 hp+w，越大越差）: A vs B' = {winABp:+.3f} | "
          f"A vs C = {winAC:+.3f}")
    print(f"② A 复现一致率（hp+hv+winner 全比）: {100 * rep_rate:.0f}% ({rep_ok}/{n}) → "
          f"{'rng 隔离生效' if rep_rate > 0.9 else '隔离不稳'}")
    print(f"③ 三分量分报（H={args.H}）:")
    for cid, tag in ((0, 'A'), (2, 'B'), (3, 'BSPEC'), (4, 'C')):
        stat3(tag, cid)
    print(f"④ 主判据配对差 A-B'(仅hp+w): {mwA_:+.3f} (CI [{loA_:+.3f},{hiA_:+.3f}])"
          f" | A-C: {mwAC:+.3f} (CI [{loAC:+.3f},{hiAC:+.3f}])")

    # 前置验收 + 主判据（用 hp+w 分量）——协议(2026-11-07)：判读文字必须与同屏数值可机械核对。
    # 只报「数值推导的状态」，不输出方向性动作建议（换基准/R10/淹没 属用户决策，不在脚本内）。
    none_pct = 100.0 * sum(1 for r in trials if r[0][2] is None) / max(1, n)
    print(f"   H={args.H} winner None 占比 {none_pct:.0f}% (<20% 才满足 H 展开验收) ")
    win_state = []
    for tag, d_, ci_ in (("A-B'", winABp, (loA_, hiA_)), ("A-C", winAC, (loAC, hiAC))):
        cilo, cihi = ci_
        if cilo > 0:
            win_state.append(f"{tag}: 方向显著(A 更差, d={d_:+.2f} CI[{cilo:+.3f},{cihi:+.3f}])")
        elif cihi < 0:
            win_state.append(f"{tag}: 方向显著(A 更好, d={d_:+.2f} CI[{cilo:+.3f},{cihi:+.3f}])")
        else:
            win_state.append(f"{tag}: 方向不显著(CI 跨 0, d={d_:+.2f})")
    if none_pct > 20:
        print("→ 状态: 前置验收失败(H 内胜负未展开) | " + " | ".join(win_state))
    elif rep_rate <= 0.9:
        print("→ 状态: 前置验收失败(复现率 ≤90%) | " + " | ".join(win_state))
    else:
        print("→ 状态: 验收通过 | " + " | ".join(win_state))
        print(f"   hp+w 效应量 |d| = {abs(winAC):.3f} / {abs(winABp):.3f} "
              f"→ {'幅度小(约1pt/次, 离可训练尚远)' if max(abs(winAC), abs(winABp)) < 0.3 else '幅度较大'}"
              f"（对照: 整局消融 14.3pt ÷ 10.8次/局 ≈ 1.3pt/次）")


if __name__ == '__main__':
    main()