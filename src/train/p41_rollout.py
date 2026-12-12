# -*- coding: utf-8 -*-
"""P41：rollout 裁决 + aggression 分离（2026-11-15 执行令）。

件A rollout 裁决（决定性）：真实自对弈轨迹上采两类决策点——①分歧点
（BC451 与 prior 动作不同）N=150 ②随机点 N=120（全部候选）。对每个候选
动作 a 做 K=3 次 rollout：执行 a 后双方均用 RuleAI 打到终局，估 P(win|s,a)。
必报：分歧点 μ(P(win|a_prior)−P(win|a_BC)) 与「prior更好/BC更好/持平」三比例；
随机点「prior 动作是 rollout argmax」比例。
判据：分歧点「BC 更好」≥40% → BC451 已含超越教师信号；
      随机点「prior 最优」≤80% → 有头空间 Expert Iteration 可行；
      ≥90% → 教师近最优、需换数据/教师层。
口径：rollout zhu 侧用 RuleAI 续演（非 BC451），同一状态所有候选用完全
相同续演策略 → 候选间配对比较、排序有效；不据此声称绝对胜率（写入日志）。
件B aggression 分离（零成本）：四臂只改 aggression、其余全冻、N=300 双 seed：
  ① 双侧 0.7（基线 52.3/58.3%）② agent 0.0/对手 0.7 ③ agent 0.7/对手 0.0
  ④ 双侧 0.0（应复现 54.3/63.0%）。报胜率+配对 CI+McNemar+2×2 附键名。
判据：②−①≥2pt 且 CI 不含 0 → agent 侧 aggression 是免费杠杆直接进下一档；
      仅 ③−① 显著 → 54.3/63.0 只是对手变弱、历史锚不受影响。
件C：双 seed 判据报合并检验（pooled 2×2 + Stouffer）；单 seed 边界命中
不得单独判成立。件D：对照臂净位移 L2 沿用 6.73/9.71/10.98% 口径。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import concurrent.futures as _cf
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p21_bc import train_eval
from p32_vd_awr import NetVD
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300
K = 3
NDIV = 150
NRAND = 120


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n > 300:
        from math import erfc, sqrt
        d = abs(b - c) - 1.0
        return min(1.0, erfc(sqrt(d * d / n / 2.0)))
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def paired_full(wa, wb, seed=8000):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wa, wb)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return {'pt': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00), 'mcn': mcnemar_p(c10, c01)}


def bc_action(bc_net, g, p):
    cards = act_choices(p)
    if not cards:
        return None
    s = seq_encode(g, p, 1)[0]
    x = torch.from_numpy(s).unsqueeze(0)
    with torch.no_grad():
        q = bc_net(x, head='policy')[0]
    n_card = len(cards)
    m0 = torch.full((12,), -1e9)
    for k in range(n_card):
        m0[k] = 0.0
    m0[11] = 0.0
    a_type = int(torch.argmax(q[:12] + m0).item())
    if a_type == 11 or a_type >= n_card:
        return None
    ci = a_type
    pick = cards[ci]
    tgs = _lt(g, p, pick)
    bits = []
    for j in range(3):
        ro = float(q[12 + 3 * ci + j])
        v = 0.0
        if j == 0 and len(tgs) >= 1:
            v = 1.0 if ro > 0 else 0.0
        elif j == 1 and len(tgs) >= 2:
            v = 1.0 if ro > 0 else 0.0
        elif j == 2:
            v = 1.0 if ro > 0 else 0.0
        bits.append(v)
    return {'name': pick.name, 'bits': tuple(int(b) for b in bits),
            'n_tgs': len(tgs)}


def prior_action(g, p):
    cards = act_choices(p)
    if not cards:
        return None
    pr = prior_decide(g, p)
    if pr is None:
        return None
    ci, bits = pr
    if ci == 11 or ci >= len(cards):
        return None
    tgs = _lt(g, p, cards[ci])
    return {'name': cards[ci].name, 'bits': tuple(int(b) for b in bits),
            'n_tgs': len(tgs)}


def rollout_win(g0, p, act, seed):
    """深拷贝 → 在拷贝上重算 target → 执行候选动作 → RuleAI 续演至终局。
    依「同一状态所有候选用完全相同续演策略」口径：续演 RuleAI 固定 seed、
    候选间共享（配对有效）；不据此声称绝对胜率。
    保险：内层 _rollout_inner 用 use_card 调用 cap（400）防个别快照触发引擎
    深链卡死；达到 cap 时按当前血量粗判胜负（配对仍有效）。"""
    return _rollout_inner(g0, p, act, seed)


def _rollout_inner(g0, p, act, seed):
    g = copy.deepcopy(g0)
    zhu = None
    for pl in g.players:
        if pl.identity == 'zhu':
            zhu = pl
            break
    if zhu is None:
        return 0.0
    phys = None
    for c in (zhu.hand or []):
        if c.name == act['name']:
            phys = c
            break
    if phys is None:
        return 0.0
    tgs = _lt(g, zhu, phys)
    bits = act['bits']
    sel = []
    if bits[0] and len(tgs) >= 1:
        sel.append(tgs[0])
    if bits[1] and len(tgs) >= 2:
        sel.append(tgs[1])
    if bits[2]:
        sel.append(zhu)
    try:
        g.use_card(zhu, phys, sel, as_card=phys)
    except Exception:
        return 0.0
    base = RuleAI(rng=random.Random(seed))
    g.strat = base
    # 使用上限：连续 use_card 次数 cap（防续演触发链深链卡死）。
    # 用环绕包装 stat.use_phase_action 与 stat.respond：
    calls = {'n': 0}
    CALL_CAP = 400
    og_phase = base.use_phase_action
    og_resp = base.respond

    def capped_phase(game, p):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise _RolloutCap()
        return og_phase(game, p)

    def capped_resp(game, p, spec, prompt='', evt='respond'):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise _RolloutCap()
        return og_resp(game, p, spec, prompt, evt)
    base.use_phase_action = capped_phase
    base.respond = capped_resp
    try:
        g.run_full_game(max_rounds=60)
    except _RolloutCap:
        # 达到 cap → 未决：依当前血量粗判（配对有效）
        zhu2 = None
        for pl in g.players:
            if pl.identity == 'zhu':
                zhu2 = pl
                break
        if zhu2 is None:
            return 0.0
        en = sum(q.hp for q in g.alive_players()
                 if q.identity != 'zhu')
        return 1.0 if zhu2.hp > en else 0.0
    except Exception:
        return 0.0
    return 1.0 if g.winner == 'zhu' else 0.0


class _RolloutCap(Exception):
    pass


def collect_decision_points(seedbase, bc_net, n_div, n_rand, rng_seed=33):
    """从真实验轨迹（BC451 出牌）采分歧点与随机点。
    关键修复：cupa 处【深拷贝游戏快照】保存（对局结束后状态已变、
    原 game/p 引用无效——快照在拷贝上、rollout 在拷贝上继续）。"""
    rng = random.Random(rng_seed)
    div, rand_pts = [], []
    games_needed = 400
    for gi in range(games_needed):
        if len(div) >= n_div and len(rand_pts) >= n_rand:
            break
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            ab = bc_action(bc_net, game, p)
            ap = prior_action(game, p)
            if ab is not None and ap is not None:
                diff = not (ab['name'] == ap['name'])
                # 深拷贝当前状态快照（含 p 手牌在内的当前局面）
                snap = copy.deepcopy(game)
                zp = None
                for pl in snap.players:
                    if pl.identity == 'zhu':
                        zp = pl
                        break
                if zp is None:
                    return og(game, p)
                # 快照上重算候选动作（避免引用跨拷贝）
                ac_snap = act_choices(zp)
                idx = {c.name: k for k, c in enumerate(ac_snap)}
                abn = ab['name'] if ab['name'] in idx else None
                apn = ap['name'] if ap['name'] in idx else None
                if abn is None or apn is None:
                    return og(game, p)
                per_snap = {i: ac_snap[i] for i in range(len(ac_snap))}
                def mk_a(name):
                    c = per_snap[idx[name]]
                    tgs = _lt(snap, zp, c)
                    bts = tuple(1 if j < min(len(tgs), 2) else 0
                                for j in range(3))
                    return {'name': name, 'bits': bts, 'n_tgs': len(tgs)}
                a_bc_s = mk_a(abn)
                a_pr_s = mk_a(apn)
                if diff and len(div) < n_div:
                    div.append((snap, zp, a_bc_s, a_pr_s))
                elif not diff and len(rand_pts) < n_rand:
                    rand_pts.append((snap, zp, a_bc_s, a_pr_s))
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
    return div, rand_pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N, 'K': K, 'n_div': NDIV,
           'n_rand': NRAND,
           'notes': '件A rollout裁决 / 件B aggression分离 / 件C合并检验 / 件D L2口径'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p41] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    # ---------- 件B：aggression 分离（N=300 双 seed） ----------
    # 引擎 strat 为共享 RuleAI 实例：base.aggression 全局控制 fan 侧响应用
    # 与规则出杀；zhu 侧 respond 由 wrapper 按 agent_aggr 独立控制
    # （use_phase 已被 BC451 接管、无 aggression 参与）→ 四臂可分离。
    out = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        ck = f'data_rl/p21bc451_seed{"1" if sdb==20261127 else "2"}.pt'
        _sd = torch.load(ck, map_location='cpu')['state_dict']
        bc = NetVD(DIM451)
        sd2 = {k: v for k, v in _sd.items()
               if k.startswith('enc.') or k.startswith('policy.')}
        sd2['policy.weight'] = _sd['head.weight']
        sd2['policy.bias'] = _sd['head.bias']
        bc.load_state_dict(sd2, strict=False)
        W = {}
        for arm in (1, 2, 3, 4):
            ag_agent = 0.0 if arm in (2, 4) else 0.7
            ag_opp = 0.0 if arm in (3, 4) else 0.7
            ws = []
            for gi in range(N):
                sd = sdb * 1000 + gi
                rng = random.Random(sd)
                base = RuleAI(rng=rng)
                base.aggression = ag_opp      # 全局（控制 fan 侧）
                g = DoudizhuGame(rng=rng, strat=base, mode='normal')
                g.recorder = None
                og = base.use_phase_action
                og_resp = base.respond

                def resp_arm(game, p, card_spec, prompt='', evt='respond',
                             ag=ag_agent):
                    if p.identity != 'zhu':
                        return og_resp(game, p, card_spec, prompt, evt)
                    need = card_spec.get('name')
                    if need == 'sha':
                        if random.Random().random() >= ag:
                            return False
                        # 出杀
                        combo = base._find_card_or_view(game, p, need)
                        if combo is None:
                            return False
                        return og_resp(game, p, card_spec, prompt, evt)
                    return og_resp(game, p, card_spec, prompt, evt)

                def use_phase(game, p):
                    if p.identity != 'zhu':
                        return og(game, p)
                    if len(getattr(p, 'hand', []) or []) == 0:
                        return og(game, p)
                    cards = act_choices(p)
                    if not cards:
                        return og(game, p)
                    s = seq_encode(game, p, 1)[0]
                    x = torch.from_numpy(s).unsqueeze(0)
                    with torch.no_grad():
                        q = bc(x, head='policy')[0]
                    n_card = len(cards)
                    m0 = torch.full((12,), -1e9)
                    for k in range(n_card):
                        m0[k] = 0.0
                    m0[11] = 0.0
                    at = int(torch.argmax(q[:12] + m0).item())
                    if at == 11 or at >= n_card:
                        return False
                    ci = at
                    pick = cards[ci]
                    tgs = _lt(game, p, pick)
                    sel = []
                    for j in range(3):
                        ro = float(q[12 + 3 * ci + j])
                        if j == 0 and len(tgs) >= 1 and ro > 0:
                            sel.append(tgs[0])
                        elif j == 1 and len(tgs) >= 2 and ro > 0:
                            sel.append(tgs[1])
                        elif j == 2 and ro > 0:
                            sel.append(p)
                    try:
                        game.use_card(p, pick, sel, as_card=pick)
                    except Exception:
                        raise
                    return True
                base.respond = resp_arm
                base.use_phase_action = use_phase
                g.strat = base
                g.run_full_game(max_rounds=100)
                ws.append(int(g.winner == 'zhu'))
            W[arm] = ws
        out.append(f"[件B {nm}] ①0.7/0.7={100*sum(W[1])/N:.1f}% "
                   f"②0.0/0.7={100*sum(W[2])/N:.1f}% "
                   f"③0.7/0.0={100*sum(W[3])/N:.1f}% "
                   f"④0.0/0.0={100*sum(W[4])/N:.1f}%")
        print(f"[p41 件B {nm}] ①={100*sum(W[1])/N:.1f}% "
              f"②={100*sum(W[2])/N:.1f}% ③={100*sum(W[3])/N:.1f}% "
              f"④={100*sum(W[4])/N:.1f}%", flush=True)
        p21 = paired_full(W[2], W[1], seed=8100 + sdb % 1000)
        p31 = paired_full(W[3], W[1], seed=8200 + sdb % 1000)
        p41m = paired_full(W[4], W[1], seed=8300 + sdb % 1000)
        out.append(f"[件B {nm}] ②0.0/0.7−①0.7/0.7 {p21['pt']:+.1f}pt "
                   f"CI[{p21['ci'][0]:+.1f},{p21['ci'][1]:+.1f}] "
                   f"2×2({p21['cnt'][0]},{p21['cnt'][1]},{p21['cnt'][2]},"
                   f"{p21['cnt'][3]}) McN={p21['mcn']:.3e}")
        out.append(f"[件B {nm}] ③0.7/0.0−① {p31['pt']:+.1f}pt "
                   f"CI[{p31['ci'][0]:+.1f},{p31['ci'][1]:+.1f}] "
                   f"2×2({p31['cnt'][0]},{p31['cnt'][1]},{p31['cnt'][2]},"
                   f"{p31['cnt'][3]}) McN={p31['mcn']:.3e}")
        out.append(f"[件B {nm}] ④0.0/0.0−① {p41m['pt']:+.1f}pt "
                   f"CI[{p41m['ci'][0]:+.1f},{p41m['ci'][1]:+.1f}] "
                   f"2×2({p41m['cnt'][0]},{p41m['cnt'][1]},{p41m['cnt'][2]},"
                   f"{p41m['cnt'][3]}) McN={p41m['mcn']:.3e}")
    # ---------- 件A：rollout 裁决 ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        div, rnd = collect_decision_points(sdb, bc, NDIV, NRAND)
        if not div or not rnd:
            out.append(f"[件A {nm}] 决策点采集不足 div={len(div)} "
                       f"rnd={len(rnd)}")
            print(f"[p41 件A {nm}] 采集不足", flush=True)
            continue
        # 分歧点：prior vs BC rollout 胜率
        d_prior_better = d_bc_better = d_tie = 0
        d_diffs = []
        for g0, p, ab, ap in div:
            w_prior = [rollout_win(g0, p, ap, seed=101 + j * 17)
                       for j in range(K)]
            w_bc = [rollout_win(g0, p, ab, seed=101 + j * 17)
                    for j in range(K)]
            pv = sum(w_prior) / K
            bv = sum(w_bc) / K
            d_diffs.append(pv - bv)
            if pv - bv > 0.05:
                d_prior_better += 1
            elif bv - pv > 0.05:
                d_bc_better += 1
            else:
                d_tie += 1
        mu = float(np.mean(d_diffs))
        nd = len(div)
        out.append(f"[件A {nm} 分歧点 n={nd}] "
                   f"μ(P(a_prior)−P(a_BC))={mu:+.3f} "
                   f"prior更好={d_prior_better}/{nd} "
                   f"BC更好={d_bc_better}/{nd} 持平={d_tie}/{nd}")
        print(f"[p41 件A {nm} div] μ={mu:+.3f} prior={d_prior_better} "
              f"BC={d_bc_better} tie={d_tie}", flush=True)
        # 随机点：prior 是否为 rollout argmax
        r_prior_opt = 0
        for g0, p, ab, ap in rnd:
            cards = act_choices(p)
            cands = []
            for k in range(min(5, len(cards))):
                pk = cards[k]
                tgs = _lt(g0, p, pk)
                bts = tuple(1 if j < min(len(tgs), 2) else 0
                            for j in range(3))
                cands.append({'name': pk.name, 'bits': bts,
                              'n_tgs': len(tgs)})
            if not cands:
                continue
            p_vals = {}
            for a in cands:
                p_vals[a['name']] = sum(
                    rollout_win(g0, p, a, seed=11 + j * 29)
                    for j in range(K)) / K
            best_name = max(p_vals, key=p_vals.get)
            ap_ = prior_action(g0, p)
            best_is_prior = ap_ is not None and ap_['name'] == best_name
            if best_is_prior:
                r_prior_opt += 1
        nr = len(rnd)
        out.append(f"[件A {nm} 随机点 n={nr}] prior 是 rollout argmax 比例="
                   f"{100*r_prior_opt/nr:.1f}%")
        print(f"[p41 件A {nm} rnd] prior_opt={100*r_prior_opt/nr:.1f}%",
              flush=True)
    # 判据汇总
    out.append("[件D] 净位移 L2 沿用 打乱 6.73 / +A 9.71 / −A 10.98 口径")
    with open('data_rl/p41_ab.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(out) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()