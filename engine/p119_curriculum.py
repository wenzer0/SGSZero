# -*- coding: utf-8 -*-
"""
engine/p119_curriculum.py —— 对手强度课程学习（唯一未变过的变量）

动机（用户 P119 件0）：六个载体换了表示/规模/模式/reward/搜索，唯独对手始终是同一个
强规则 AI —— 弱策略从随机初始化就要打赢手写规则，学习曲线是垂直的墙。
本档按课程逐级升强：L0 随机合法动作 → L1 贪心单张打分 → L2 现有强 RuleAI。

技术（件2）：
  - 调用方层接线：CurriculumPolicy.use_phase_action 按 p.seat 分流
      target_seat(0) → actor（P118 动作 one-hot + PTIE critic）
      其余座位 → 当前课程等级的对手策略
  - 动作表示：4×15 one-hot（60 维）；PTIE critic 用完美信息（仅训练）
  - reward：稀疏 ±1；每级 N=1 万局，留 loss/胜率曲线
  - 评估：**统一对 L2 强规则 AI**（同批 seed、胜负两侧、Wilson CI），不拿弱对手胜率当成果

用法：
  .venv/Scripts/python.exe engine/p119_curriculum.py --per-level 10000 --evals 120
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p118_douzero_repro import (
    Actor, Critic, card_onehot, state_repr, state_repr_perfect, legal_actions, wilson,
)


class RandomOpp(RuleAI):
    """L0：随机合法动作。"""
    def __init__(self, rng=None):
        super().__init__(rng=rng)

    def use_phase_action(self, game, p):
        acts = legal_actions(game, p)
        if not acts:
            return super().use_phase_action(game, p)
        c, t = acts[self.rng.randrange(len(acts))]
        self._play(game, p, ([c], None), t)
        return True


GREEDY_W = [0.0, 0.35, 0.25, -0.10, -0.15, -0.05, 0.05]   # bias/sha/atk/def/equip/other/num


class GreedyOpp(RuleAI):
    """L1：贪心单张打分（用 7 维 φ 线性打分，非 RuleAI）。"""
    def __init__(self, rng=None):
        super().__init__(rng=rng)

    def _phi(self, c):
        n = getattr(c, 'name', '')
        is_sha = 1.0 if n == 'sha' else 0.0
        is_atk = 1.0 if n in ('nanman', 'wanjian', 'juedou', 'guohe', 'shunshou', 'huogong', 'jiedao') else 0.0
        is_def = 1.0 if n in ('shan', 'tao', 'wuxie') else 0.0
        is_eq = 1.0 if getattr(c, 'cardtype', '') == 'equip' else 0.0
        is_other = 1.0 if not (is_sha or is_atk or is_def or is_eq) else 0.0
        return [1.0, is_sha, is_atk, is_def, is_eq, is_other, (getattr(c, 'number', 5) or 5) / 13.0]

    def use_phase_action(self, game, p):
        acts = legal_actions(game, p)
        if not acts:
            return super().use_phase_action(game, p)
        best = max(acts, key=lambda ct: sum(w * x for w, x in zip(GREEDY_W, self._phi(ct[0]))))
        c, t = best
        self._play(game, p, ([c], None), t)
        return True


class CurriculumPolicy(RuleAI):
    """seat target 用 actor；其余座位按课程等级。"""

    def __init__(self, rng=None, actor=None, critic=None, level='L2', target_seat=0,
                 trace=None, explore=True, temp=1.0):
        super().__init__(rng=rng)
        self.actor, self.critic = actor, critic
        self.level = level
        self.target_seat = target_seat
        self.trace = trace if trace is not None else []
        self.explore = explore
        self.temp = temp
        self._rnd_opp = RandomOpp(rng=rng)
        self._greedy_opp = GreedyOpp(rng=rng)

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) != self.target_seat:
            if self.level == 'L0':
                return self._rnd_opp.use_phase_action(game, p)
            if self.level == 'L1':
                return self._greedy_opp.use_phase_action(game, p)
            return RuleAI.use_phase_action(self, game, p)   # L2 = 强规则 AI
        if self.actor is None:
            return RuleAI.use_phase_action(self, game, p)
        acts = legal_actions(game, p)
        if not acts:
            return RuleAI.use_phase_action(self, game, p)
        s = torch.tensor(state_repr(game, p), dtype=torch.float32)
        avec = torch.tensor(np.stack([card_onehot(c) for c, _ in acts]), dtype=torch.float32)
        with torch.no_grad():
            q = self.actor(s, avec)
        if self.explore and self.temp > 0:
            idx = int(torch.multinomial(torch.softmax(q / self.temp, dim=0), 1).item())
        else:
            idx = int(torch.argmax(q).item())
        self.trace.append({
            's': state_repr(game, p), 'sp': state_repr_perfect(game, p),
            'acts': np.stack([card_onehot(c) for c, _ in acts]),
            'chosen': idx,
            'lp': float(torch.log_softmax(q / max(self.temp, 1e-6), dim=0)[idx].item()),
            'identity': getattr(p, 'identity', None),
        })
        c, t = acts[idx]
        self._play(game, p, ([c], None), t)
        return True


def train_level(args, actor, critic, level, opt_a, opt_c, games):
    log = []
    t0 = time.time()
    wins = 0; done = 0
    for i in range(games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        trace = []
        pol = CurriculumPolicy(rng=rng, actor=actor, critic=critic, level=level, trace=trace,
                               explore=True, temp=args.temp)
        game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        if not trace:
            continue
        ident = trace[0]['identity']
        R = 0.0 if (winner is None or ident is None) else (1.0 if winner == ident else -1.0)
        if winner is not None:
            done += 1
            if R > 0:
                wins += 1
        la_sum = lc_sum = 0.0
        for tr in trace:
            s = torch.tensor(tr['s'], dtype=torch.float32)
            sp = torch.tensor(tr['sp'], dtype=torch.float32)
            a = torch.tensor(tr['acts'], dtype=torch.float32)
            q = actor(s, a)
            lp = torch.log_softmax(q / max(args.temp, 1e-6), dim=0)[tr['chosen']]
            v = critic(sp, a)[tr['chosen']]
            adv = R - v.detach()
            loss_a = -(adv * lp)
            loss_c = (v - R) ** 2
            opt_a.zero_grad(); loss_a.backward(retain_graph=True); opt_a.step()
            opt_c.zero_grad(); loss_c.backward(); opt_c.step()
            la_sum += float(loss_a.item()); lc_sum += float(loss_c.item())
        if (i + 1) % 1000 == 0 or i == games - 1:
            la = la_sum / max(1, len(trace)); lc = lc_sum / max(1, len(trace))
            wr = wins / max(1, done)
            print(f'[{level}] {i+1}/{games} loss_a={la:.4f} loss_c={lc:.4f} 对{level}胜率={wr:.3f} '
                  f'{(time.time()-t0)/max(1,i+1):.3f}s/g', flush=True)
            log.append({'i': i + 1, 'loss_a': la, 'loss_c': lc, 'winVsLevel': wr, 'done': done})
    return log, wins, done


def evaluate_vs_L2(args, actor, games=120, seed_start=950000):
    """统一对 L2 强规则 AI 评估（对手座位全是 RuleAI）"""
    rows = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        pol = CurriculumPolicy(rng=rng, actor=actor, critic=None, level='L2',
                               explore=False, temp=0.0)
        game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-level', type=int, default=10000, dest='per_level')
    ap.add_argument('--seed-start', type=int, default=0, dest='seed_start')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--evals', type=int, default=120)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)

    actor = Actor(); critic = Critic()
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr)
    print(f'[init] actor={sum(p.numel() for p in actor.parameters())} '
          f'critic={sum(p.numel() for p in critic.parameters())}', flush=True)

    # 基线：随机初始化 actor 对 L2（同批 seed）
    base = evaluate_vs_L2(args, actor, games=args.evals, seed_start=950000)
    print(f"[base] 随机 actor vs L2 强规则: {base['won']}/{base['done']} = {base['winRate']:.3f} "
          f"CI {base['ci'][0]:.3f}..{base['ci'][1]:.3f}", flush=True)

    results = {'base': base, 'levels': []}
    for level in ('L0', 'L1', 'L2'):
        print(f'\n===== 课程 {level}（{args.per_level} 局）=====', flush=True)
        log, wins, done = train_level(args, actor, critic, level, opt_a, opt_c, args.per_level)
        ev = evaluate_vs_L2(args, actor, games=args.evals, seed_start=950000)
        print(f"[{level}] 训练内对{level}胜率={wins/max(1,done):.3f}；"
              f"评估对 L2 强规则: {ev['won']}/{ev['done']} = {ev['winRate']:.3f} "
              f"CI {ev['ci'][0]:.3f}..{ev['ci'][1]:.3f}", flush=True)
        results['levels'].append({'level': level, 'log': log, 'winVsLevel': wins / max(1, done),
                                  'evalVsL2': ev})
        torch.save(actor.state_dict(), os.path.join(args.out, f'p119_actor_after_{level}.pt'))

    final = results['levels'][-1]['evalVsL2']
    diff = final['winRate'] - base['winRate']
    print(f'\n===== 最终 =====')
    print(f"随机基线 vs L2 = {base['winRate']:.3f} CI {base['ci'][0]:.3f}..{base['ci'][1]:.3f}")
    print(f"课程末级 vs L2 = {final['winRate']:.3f} CI {final['ci'][0]:.3f}..{final['ci'][1]:.3f}")
    print(f"差 = {diff*100:+.1f}pt")
    results['diff'] = diff
    results['config'] = vars(args)
    with open(os.path.join(args.out, 'p119_curriculum.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print('saved p119_curriculum.json')


if __name__ == '__main__':
    main()
