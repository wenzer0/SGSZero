# -*- coding: utf-8 -*-
"""P41 复核（只读）：三条测量缺陷的量化
(1) rollout 状态分解：win / loss / cap / exception / no_card —— 检查
    `except Exception: return 0.0` 是否把异常当失败、是否双臂不等。
(2) 随机点 argmax 的噪声基线：K=3 → 值域 {0,1/3,2/3,1}，
    纯噪声下 P(prior 是 argmax) = 1/n_cand。报 E[1/n] 与实测比较。
(3) 动作替换缺陷：cands_all 用 canonical bits 覆盖 BC/prior 实际 bits，
    统计实际 bits != canonical bits 的比例（=被替换的动作占比）。
"""
import sys, os, copy, random, math, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p41_rollout import bc_action, prior_action, _RolloutCap
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

K = 3
NDIV = 40
NSAME = 30


def cands_all(snap, zp):
    cards = act_choices(zp)
    cands = []
    for c in cards:
        tgs = _lt(snap, zp, c)
        bts = tuple(1 if j < min(len(tgs), 2) else 0 for j in range(3))
        cands.append({'name': c.name, 'bits': bts, 'n_tgs': len(tgs)})
    return cands


def collect(seedbase, bc_net, n_div, n_same, games_cap=300):
    div, same = [], []
    for gi in range(games_cap):
        if len(div) >= n_div and len(same) >= n_same:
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
            if ab is None or ap is None:
                return og(game, p)
            diff = ab['name'] != ap['name']
            if not ((diff and len(div) < n_div) or (not diff and len(same) < n_same)):
                return og(game, p)
            snap = copy.deepcopy(game)
            zp = None
            for pl in snap.players:
                if pl.identity == 'zhu':
                    zp = pl
                    break
            if zp is None:
                return og(game, p)
            cs = cands_all(snap, zp)
            names = [c['name'] for c in cs]
            if ab['name'] not in names or ap['name'] not in names:
                return og(game, p)
            idx = {c['name']: c for c in cs}
            rec = dict(snap=snap, zp=zp, ab=ab, ap=ap, cs=cs, idx=idx)
            (div if diff else same).append(rec)
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
    return div, same


def rollout_status(g0, p, act, seed):
    """返回 (status, win01)。status ∈ win/loss/cap/exception/no_card。"""
    g = copy.deepcopy(g0)
    zhu = None
    for pl in g.players:
        if pl.identity == 'zhu':
            zhu = pl
            break
    if zhu is None:
        return 'exception', 0.0
    phys = None
    for c in (zhu.hand or []):
        if c.name == act['name']:
            phys = c
            break
    if phys is None:
        return 'no_card', 0.0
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
        return 'exception', 0.0
    base = RuleAI(rng=random.Random(seed))
    g.strat = base
    calls = {'n': 0}
    CAP = 400
    og_phase = base.use_phase_action
    og_resp = base.respond

    def capped_phase(game, p):
        calls['n'] += 1
        if calls['n'] > CAP:
            raise _RolloutCap()
        return og_phase(game, p)

    def capped_resp(game, p, spec, prompt='', evt='respond'):
        calls['n'] += 1
        if calls['n'] > CAP:
            raise _RolloutCap()
        return og_resp(game, p, spec, prompt, evt)

    base.use_phase_action = capped_phase
    base.respond = capped_resp
    try:
        g.run_full_game(max_rounds=60)
    except _RolloutCap:
        z2 = None
        for pl in g.players:
            if pl.identity == 'zhu':
                z2 = pl
                break
        if z2 is None:
            return 'cap', 0.0
        en = sum(q.hp for q in g.alive_players() if q.identity != 'zhu')
        return 'cap', 1.0 if z2.hp > en else 0.0
    except Exception:
        return 'exception', 0.0
    return ('win', 1.0) if g.winner == 'zhu' else ('loss', 0.0)


def main():
    OUT = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        div, same = collect(sdb, bc, NDIV, NSAME)
        OUT.append(f"[{nm}] 采集: 分歧 {len(div)} / 一致 {len(same)}")

        # (3) 动作替换缺陷
        nb_sub = np_sub = 0
        for rec in div + same:
            for key in ('ab', 'ap'):
                a = rec[key]
                canon = rec['idx'][a['name']]
                np_sub += 1
                if tuple(a['bits']) != tuple(canon['bits']):
                    nb_sub += 1
        OUT.append(f"[{nm}] (3) 实际 bits 被 canonical 覆盖: {nb_sub}/{np_sub} "
                   f"= {100.0*nb_sub/max(1,np_sub):.1f}%")

        # (1) 分歧点：状态分解（双臂各 K 次）
        stat = {'bc': {}, 'pr': {}}
        diffs = []
        for rec in div:
            vals = {}
            for arm in ('bc', 'pr'):
                a = rec['ab'] if arm == 'bc' else rec['ap']
                ws = []
                for j in range(K):
                    st, w = rollout_status(rec['snap'], rec['zp'], a, 101 + j * 17)
                    stat[arm][st] = stat[arm].get(st, 0) + 1
                    ws.append(w)
                vals[arm] = sum(ws) / K
            if vals['bc'] == 0.0 and vals['pr'] == 0.0:
                continue
            diffs.append(vals['pr'] - vals['bc'])
        for arm in ('bc', 'pr'):
            d = stat[arm]
            tot = sum(d.values())
            OUT.append(f"[{nm}] (1) 分歧点 {arm} 臂状态: " +
                       " ".join(f"{k}={v}({100.0*v/max(1,tot):.1f}%)"
                                for k, v in sorted(d.items())) +
                       f" 总{tot}")
        if diffs:
            OUT.append(f"[{nm}] (1) 分歧点 μ={np.mean(diffs):+.3f} n={len(diffs)}")

        # (2) 随机点：噪声基线
        obs = 0; base_exp = 0.0; valid = 0; tie_sizes = []; ncs = []
        allzero = 0
        for rec in same:
            pv = {}
            for a in rec['cs']:
                pv[a['name']] = sum(
                    rollout_status(rec['snap'], rec['zp'], a, 11 + j * 29)[1]
                    for j in range(K)) / K
            n = len(pv)
            ncs.append(n)
            if max(pv.values()) == 0.0:
                allzero += 1
                continue
            valid += 1
            base_exp += 1.0 / n
            mx = max(pv.values())
            tie_sizes.append(sum(1 for v in pv.values() if v == mx))
            best = max(pv, key=pv.get)
            if rec['ap']['name'] == best:
                obs += 1
        OUT.append(f"[{nm}] (2) 随机点 valid={valid}/{len(same)} "
                   f"(全0跳过={allzero}) 平均候选数={np.mean(ncs):.2f} "
                   f"中位={int(np.median(ncs))}")
        OUT.append(f"[{nm}] (2) prior-argmax 实测={obs}/{valid} "
                   f"= {100.0*obs/max(1,valid):.1f}% | 纯噪声基线 E[1/n]="
                   f"{100.0*base_exp/max(1,valid):.1f}%")
        if tie_sizes:
            OUT.append(f"[{nm}] (2) argmax 并列数: 平均={np.mean(tie_sizes):.2f} "
                       f"最大={int(max(tie_sizes))} "
                       f"唯一最大占比={100.0*sum(1 for t in tie_sizes if t==1)/len(tie_sizes):.1f}%")
    txt = "\n".join(OUT)
    print(txt, flush=True)
    with open('data_rl/p41x_audit.log', 'w', encoding='utf-8') as f:
        f.write(txt + "\n")


if __name__ == '__main__':
    main()
