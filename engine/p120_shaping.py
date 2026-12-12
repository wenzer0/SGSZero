# -*- coding: utf-8 -*-
"""
engine/p120_shaping.py —— normal 尺子上的势函数 shaping 配对测试（唯一执行项）

目的：一次性回答「奖励信息太少是不是瓶颈」。只改 reward，其余全部冻结。

冻结项（件三）：
  - actor/critic = P118 结构（4×15 one-hot 动作 + PTIE critic）
  - init: torch.manual_seed(1234)（两臂同 init）
  - optimizer lr=1e-3；mode='normal'；对手全为 L2 RuleAI
  - 每臂 10,000 局；评估同批 seed 950000..950119（120 局）

两臂：
  A 对照：reward = 终局 ±1
  B 实验：reward = 终局 ±1 + shaping，discounted：γ·Φ(s′) − Φ(s)
     Φ(s) = 阵营 hp 差项 + 出牌进度项（均与目标同阵营，只从状态算）
       hpDiff   = (己方阵营总 hp − 对方阵营总 hp) / 初始总 hp
       progress = (初始手牌数 − 当前手牌数) / 初始手牌数   （己方阵营）
       Φ = w_hp · hpDiff + w_prog · progress
     γ 与权重写入 config；严禁使用「某张牌该不该出」这类标签

判定（写死）：
  门禁：两臂 loss 有变化 且 动作分布前后不同 → 否则「训练没跑起来」，不计入结论
  主判据：B−A 同批 seed 配对（McNemar 精确检验 + 配对差 CI），B−A ≥ 10pt 且配对 CI 下界 > 0
  止损：B 与 A 都 ≈0.200 且门禁通过 → 「奖励密度未检出方向」

用法：
  .venv/Scripts/python.exe engine/p120_shaping.py --games-per-arm 10000 --evals 120
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from math import comb

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p118_douzero_repro import (
    Actor, Critic, card_onehot, state_repr, state_repr_perfect, legal_actions, wilson,
)

GAMMA = 0.99
W_HP = 1.0
W_PROG = 0.5


def phi_state(game, p):
    """势函数 Φ(s)：只从状态算，与目标同阵营。"""
    me_side = p.identity
    alive = game.alive_players()
    mine = [q for q in alive if q is p or (q.identity == me_side and me_side in ('zhu', 'fan'))]
    foes = [q for q in alive if q not in mine]
    hp_mine = sum(q.hp for q in mine)
    hp_foe = sum(q.hp for q in foes)
    denom = max(1.0, float(sum(q.maxHp for q in game.players)))
    hp_diff = (hp_mine - hp_foe) / denom
    # 出牌进度：己方阵营剩余手牌越少越好（用当前手牌数 / 初始 4 张近似）
    prog = (sum(len(q.hand) for q in mine)) / (4.0 * max(1, len(mine)))
    return W_HP * hp_diff + W_PROG * (1.0 - prog)


class ShapedPolicy(RuleAI):
    def __init__(self, rng=None, actor=None, critic=None, use_shaping=False,
                 target_seat=0, trace=None, explore=True, temp=1.0):
        super().__init__(rng=rng)
        self.actor, self.critic = actor, critic
        self.use_shaping = use_shaping
        self.target_seat = target_seat
        self.trace = trace if trace is not None else []
        self.explore = explore
        self.temp = temp

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) != self.target_seat or self.actor is None:
            return super().use_phase_action(game, p)
        acts = legal_actions(game, p)
        if not acts:
            return super().use_phase_action(game, p)
        s = torch.tensor(state_repr(game, p), dtype=torch.float32)
        avec = torch.tensor(np.stack([card_onehot(c) for c, _ in acts]), dtype=torch.float32)
        with torch.no_grad():
            q = self.actor(s, avec)
        if self.explore and self.temp > 0:
            idx = int(torch.multinomial(torch.softmax(q / self.temp, dim=0), 1).item())
        else:
            idx = int(torch.argmax(q).item())
        phi_before = phi_state(game, p) if self.use_shaping else 0.0
        self.trace.append({
            's': state_repr(game, p), 'sp': state_repr_perfect(game, p),
            'acts': np.stack([card_onehot(c) for c, _ in acts]),
            'chosen': idx,
            'lp': float(torch.log_softmax(q / max(self.temp, 1e-6), dim=0)[idx].item()),
            'identity': getattr(p, 'identity', None),
            'phi': phi_before,
        })
        c, t = acts[idx]
        self._play(game, p, ([c], None), t)
        return True


def train_arm(args, actor, critic, opt_a, opt_c, use_shaping, games, tag):
    log = []
    hist_before = None
    hist_after = None
    t0 = time.time()
    for i in range(games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        trace = []
        pol = ShapedPolicy(rng=rng, actor=actor, critic=critic, use_shaping=use_shaping,
                           trace=trace, explore=True, temp=args.temp)
        game = DoudizhuGame(rng=rng, strat=pol, mode='normal')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        if not trace:
            continue
        ident = trace[0]['identity']
        R_term = 0.0 if (winner is None or ident is None) else (1.0 if winner == ident else -1.0)
        # 记录动作分布（训练前 100 局 / 最后 100 局的 chosen 索引分布近似）
        if i < 100:
            if hist_before is None:
                hist_before = np.zeros(8)
            for tr in trace:
                hist_before[min(7, len(tr['acts']) - 1)] += 1
        if i >= games - 100:
            if hist_after is None:
                hist_after = np.zeros(8)
            for tr in trace:
                hist_after[min(7, len(tr['acts']) - 1)] += 1
        # shaping：γ·Φ(s') − Φ(s) —— 这里用「决策后局面」的 Φ 逐点累加
        la_sum = lc_sum = 0.0
        n_tr = len(trace)
        for k, tr in enumerate(trace):
            s = torch.tensor(tr['s'], dtype=torch.float32)
            sp = torch.tensor(tr['sp'], dtype=torch.float32)
            a = torch.tensor(tr['acts'], dtype=torch.float32)
            q = actor(s, a)
            lp = torch.log_softmax(q / max(args.temp, 1e-6), dim=0)[tr['chosen']]
            v = critic(sp, a)[tr['chosen']]
            R = R_term
            if use_shaping:
                phi_next = trace[k + 1]['phi'] if (k + 1 < n_tr) else phi_state(game, [q for q in game.players if getattr(q, 'seat', -1) == 0][0])
                R = R_term + (GAMMA * phi_next - tr['phi'])
            adv = R - v.detach()
            loss_a = -(adv * lp)
            loss_c = (v - R) ** 2
            opt_a.zero_grad(); loss_a.backward(retain_graph=True); opt_a.step()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            la_sum += float(loss_a.item()); lc_sum += float(loss_c.item())
        if (i + 1) % 1000 == 0 or i == games - 1:
            la = la_sum / max(1, n_tr); lc = lc_sum / max(1, n_tr)
            print(f'[{tag}] {i+1}/{games} loss_a={la:.4f} loss_c={lc:.4f} '
                  f'{(time.time()-t0)/max(1,i+1):.3f}s/g', flush=True)
            log.append({'i': i + 1, 'loss_a': la, 'loss_c': lc})
    return log, hist_before, hist_after


def evaluate(args, actor, games=120, seed_start=950000):
    rows = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        pol = ShapedPolicy(rng=rng, actor=actor, critic=None, use_shaping=False,
                           explore=False, temp=0.0)
        game = DoudizhuGame(rng=rng, strat=pol, mode='normal')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        me = [p for p in game.players if getattr(p, 'seat', -1) == 0][0]
        ident = getattr(me, 'identity', None)
        rows.append({'seed': seed, 'identity': ident, 'winner': winner,
                     'won': (winner == ident) if winner is not None else None})
    done = [r for r in rows if r['won'] is not None]
    won = sum(1 for r in done if r['won'])
    p, lo, hi = wilson(won, len(done))
    zhu = [r for r in done if r['identity'] == 'zhu']
    fan = [r for r in done if r['identity'] == 'fan']
    return {'games': len(rows), 'done': len(done), 'won': won, 'winRate': p, 'ci': [lo, hi],
            'zhu': {'n': len(zhu), 'won': sum(1 for r in zhu if r['won'])},
            'fan': {'n': len(fan), 'won': sum(1 for r in fan if r['won'])}, 'detail': rows}


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) * 2 / (2 ** n)
    return min(1.0, p)


def paired_ci(diffs, z=1.96):
    if not diffs:
        return [0.0, 0.0, 0.0]
    arr = np.array(diffs, dtype=np.float64)
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return [m, m - z * se, m + z * se]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-per-arm', type=int, default=10000, dest='games_per_arm')
    ap.add_argument('--seed-start', type=int, default=0, dest='seed_start')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--evals', type=int, default=120)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)

    arms = {}
    for arm, shaping in (('A', False), ('B', True)):
        # 两臂同 init：每臂重置同一 seed
        torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)
        actor = Actor(); critic = Critic()
        opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr)
        opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr)
        print(f'\n===== 臂 {arm}（shaping={shaping}，{args.games_per_arm} 局）=====', flush=True)
        log, hb, ha = train_arm(args, actor, critic, opt_a, opt_c, shaping, args.games_per_arm, arm)
        torch.save(actor.state_dict(), os.path.join(args.out, f'p120_actor_{arm}.pt'))
        ev = evaluate(args, actor, games=args.evals, seed_start=950000)
        print(f"[{arm}] 评估: {ev['won']}/{ev['done']} = {ev['winRate']:.3f} "
              f"CI {ev['ci'][0]:.3f}..{ev['ci'][1]:.3f} zhu {ev['zhu']['won']}/{ev['zhu']['n']} "
              f"fan {ev['fan']['won']}/{ev['fan']['n']}", flush=True)
        arms[arm] = {'log': log, 'eval': ev,
                     'hist_before': (hb.tolist() if hb is not None else None),
                     'hist_after': (ha.tolist() if ha is not None else None)}

    # 配对：同批 seed
    A = {r['seed']: r['won'] for r in arms['A']['eval']['detail']}
    B = {r['seed']: r['won'] for r in arms['B']['eval']['detail']}
    seeds = sorted(set(A) & set(B))
    onlyB = sum(1 for s in seeds if B[s] is True and A[s] is not True)
    onlyA = sum(1 for s in seeds if A[s] is True and B[s] is not True)
    both = sum(1 for s in seeds if A[s] is True and B[s] is True)
    none = sum(1 for s in seeds if A[s] is not True and B[s] is not True)
    diffs = [((1.0 if B[s] is True else 0.0) - (1.0 if A[s] is True else 0.0)) for s in seeds]
    ci = paired_ci(diffs)
    pval = mcnemar_p(onlyB, onlyA)
    diff_rate = (onlyB - onlyA) / max(1, len(seeds))
    print(f'\n===== 配对（同批 {len(seeds)} seed）=====')
    print(f'仅B胜={onlyB} 仅A胜={onlyA} 皆胜={both} 皆负={none}')
    print(f'McNemar 精确双侧 p = {pval:.4f}')
    print(f'配对差 = {diff_rate*100:+.1f}pt  CI = {ci[1]*100:+.1f}..{ci[2]*100:+.1f}pt')

    # 门禁
    def loss_changed(log):
        if len(log) < 2:
            return False
        first = log[0]['loss_a']; last = log[-1]['loss_a']
        return abs(last - first) > 1e-6
    gate_loss = loss_changed(arms['A']['log']) and loss_changed(arms['B']['log'])
    def hist_changed(hb, ha):
        if hb is None or ha is None:
            return False
        a = np.array(hb); b = np.array(ha)
        return bool(np.abs(a / max(1, a.sum()) - b / max(1, b.sum())).max() > 1e-3)
    gate_hist = hist_changed(arms['A']['hist_before'], arms['A']['hist_after']) and \
                hist_changed(arms['B']['hist_before'], arms['B']['hist_after'])
    gate = gate_loss and gate_hist
    print(f'门禁: loss变化={gate_loss} 动作分布变化={gate_hist} → {"通过" if gate else "未通过"}')

    out = {'config': {'seedStart': args.seed_start, 'gamesPerArm': args.games_per_arm,
                      'lr': args.lr, 'temp': args.temp, 'init': 'torch.manual_seed(1234)',
                      'mode': 'normal', 'opponents': 'L2 RuleAI', 'gamma': GAMMA,
                      'phi': {'hpDiffWeight': W_HP, 'progressWeight': W_PROG,
                              'hpDiff': '(己方阵营总hp − 对方阵营总hp) / 初始总maxHp',
                              'progress': '己方阵营剩余手牌数 / (4 × 阵营人数)'},
                      'evalSeeds': [950000, 950119], 'evals': args.evals},
           'arms': arms,
           'paired': {'seeds': len(seeds), 'onlyB': onlyB, 'onlyA': onlyA, 'both': both, 'none': none,
                      'diffRate': diff_rate, 'ci': ci, 'mcnemarP': pval},
           'gate': {'lossChanged': gate_loss, 'histChanged': gate_hist, 'pass': gate}}
    with open(os.path.join(args.out, 'p120_shaping.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p120_shaping.json')


if __name__ == '__main__':
    main()
