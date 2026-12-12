# -*- coding: utf-8 -*-
"""
engine/p101_train_probe.py —— Python 载体训练信号探针（P101 移植版）

移植 bot/p101_train_probe.mjs 的：
  7 维 φ / softmax 采样 / REINFORCE(episodic ±1, running-mean baseline) / 逐局埋点
接到 engine/selfplay.py 同款载体（DoudizhuGame + RuleAI），只换调用方，不改引擎规则。

臂：W_ZERO=1 → w 恒 0、softmax 均匀、不更新（对照）；
    否则 → 训练臂（seat0 参数化策略，其余座位规则 AI = 对抗规则对手）。

用法：
  .venv/Scripts/python.exe engine/p101_train_probe.py --games 24 --seed-start 0 [--w-zero]
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

D = 7
ATK_TRICKS = {'nanman', 'wanjian', 'juedou', 'guohe', 'shunshou', 'huogong', 'jiedao',
              'bingliang', 'lebu', 'tiesuo', 'zhuman', 'qice', 'jieying'}
DEF_CARDS = {'shan', 'tao', 'wuxie'}
# 需要单目标的锦囊
SINGLE_TARGET_TRICKS = {'guohe', 'shunshou', 'huogong', 'jiedao', 'bingliang', 'lebu'}
DAMAGE_TRICKS = {'sha', 'juedou'}


class ParamPolicy(RuleAI):
    """seat 指定的座位用参数化 softmax 策略；其他座位走 RuleAI（对抗规则对手）。"""

    def __init__(self, rng=None, w=None, temp=1.0, target_seat=0, hook=None):
        super().__init__(rng=rng)
        self.w = list(w) if w is not None else [0.0] * D
        self.temp = temp
        self.target_seat = target_seat
        self.hook = hook

    # ---- φ：7 维牌级特征（与 p101_train_probe.mjs 对齐）----
    def phi(self, card):
        n = getattr(card, 'name', '')
        is_sha = 1.0 if n == 'sha' else 0.0
        is_atk = 1.0 if n in ATK_TRICKS else 0.0
        is_def = 1.0 if n in DEF_CARDS else 0.0
        is_eq = 1.0 if getattr(card, 'cardtype', '') == 'equip' else 0.0
        is_other = 1.0 if not (is_sha or is_atk or is_def or is_eq) else 0.0
        num = getattr(card, 'number', None)
        num = 5 if num is None else num
        return [1.0, is_sha, is_atk, is_def, is_eq, is_other, num / 13.0]

    def _targets_for(self, game, p, card):
        n = getattr(card, 'name', '')
        if getattr(card, 'cardtype', '') == 'equip':
            return []
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            ts = self.legal_targets(game, p, card)
            return ts[:1]
        return []

    def use_phase_action(self, game, p):
        # 非目标座位 → 纯规则 AI
        if getattr(p, 'seat', -1) != self.target_seat:
            return super().use_phase_action(game, p)

        # 候选集：规则允许使用的手牌（零打分接口）
        cands = [c for c in list(p.hand) if self.legal_use(game, p, c)]
        # 过滤掉没有合法目标的伤害/单体锦囊，避免空转
        usable = []
        for c in cands:
            n = getattr(c, 'name', '')
            if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
                if not self._targets_for(game, p, c):
                    continue
            if n == 'sha':
                used = game.sha_used_this_turn(p)
                if used >= game.sha_use_limit(p):
                    continue
            usable.append(c)
        if not usable:
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True})
            return False

        phis = [self.phi(c) for c in usable]
        scores = [sum(w * x for w, x in zip(self.w, phi)) for phi in phis]
        mx = max(scores)
        exps = [math.exp((s - mx) / self.temp) for s in scores]
        z = sum(exps)
        probs = [e / z for e in exps]

        u = self.rng.random()
        acc = 0.0
        idx = 0
        for i, pr in enumerate(probs):
            acc += pr
            if u <= acc:
                idx = i
                break

        pick = usable[idx]
        if self.hook is not None:
            mean_phi = [sum(pr * phi[d] for pr, phi in zip(probs, phis)) for d in range(D)]
            ent = -sum(pr * math.log(pr + 1e-12) for pr in probs)
            self.hook(phis[idx], mean_phi, ent, math.log(probs[idx] + 1e-12), len(usable))

        targets = self._targets_for(game, p, pick)
        self._play(game, p, ([pick], None), targets)
        return True


def wilson(wins, n, z=1.96):
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=24)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--seat', type=int, default=0)
    ap.add_argument('--max-rounds', type=int, default=200)
    ap.add_argument('--mode', default='binglin', choices=['binglin', 'normal'])
    ap.add_argument('--w-zero', action='store_true', help='对照臂：w 恒 0、不更新')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)

    w = [0.0] * D
    baseline = 0.0
    games = []
    lr = 0.0 if args.w_zero else args.lr

    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        trace = []

        def hook(phi_pick, phi_mean, ent, lp, n_cands):
            trace.append({'pick': phi_pick, 'mean': phi_mean, 'ent': ent, 'lp': lp, 'n': n_cands})

        strat = ParamPolicy(rng=rng, w=w, temp=args.temp, target_seat=args.seat, hook=hook)
        game = DoudizhuGame(rng=rng, strat=strat, mode=args.mode)
        res = game.run_full_game(max_rounds=args.max_rounds)
        winner = res.get('winner')

        # 目标座位的阵营与 reward
        me = None
        for pl in game.players:
            if getattr(pl, 'seat', -1) == args.seat:
                me = pl
                break
        identity = getattr(me, 'identity', None) if me is not None else None
        if winner is None:
            reward = 0.0
            win = None
        else:
            won = (winner == identity)
            reward = 1.0 if won else -1.0
            win = won

        adv = 0.0 if args.w_zero else (reward - baseline)
        gnorm = 0.0
        mean_ent = 0.0
        mean_lp = 0.0
        cnt = len(trace)
        if cnt:
            mean_ent = sum(t['ent'] for t in trace) / cnt
            mean_lp = sum(t['lp'] for t in trace) / cnt
            gsq = 0.0
            for t in trace:
                for d in range(D):
                    g = adv * (t['pick'][d] - t['mean'][d])
                    if not args.w_zero:
                        w[d] += lr * g
                    gsq += g * g
            gnorm = math.sqrt(gsq / (cnt * D))

        baseline = baseline + (reward - baseline) / (i + 1)
        games.append({
            'i': i, 'seed': seed, 'identity': identity, 'winner': winner,
            'victory': win, 'reward': reward, 'decisions': cnt,
            'ent': round(mean_ent, 4), 'lp': round(mean_lp, 4),
            'gnorm': round(gnorm, 5), 'baseline': round(baseline, 4),
            'w': [round(x, 4) for x in w],
        })
        print(f"[{i}] seed={seed} me={identity} winner={winner} R={reward:+.0f} "
              f"dec={cnt} lp={mean_lp:.3f} ent={mean_ent:.3f} gnorm={gnorm:.4f} "
              f"w={[round(x,3) for x in w]}", flush=True)

    # 汇总
    done = [g for g in games if g['victory'] is not None]
    n = len(done)
    print('\n================ 训练信号探针汇总 ================')
    print(f"模式={'W_ZERO(对照)' if args.w_zero else 'TRAIN'}  局数={len(games)} 完成={n} "
          f"胜={sum(1 for g in done if g['victory'])}")
    if n >= 4:
        k = max(2, n // 3)
        first, last = done[:k], done[-k:]

        def mean(arr, key):
            return sum(x[key] for x in arr) / len(arr)

        r_first, r_last = mean(first, 'reward'), mean(last, 'reward')
        lp_first, lp_last = mean(first, 'lp'), mean(last, 'lp')
        ent_first, ent_last = mean(first, 'ent'), mean(last, 'ent')
        gn_first, gn_last = mean(first, 'gnorm'), mean(last, 'gnorm')
        wr = sum(1 for g in done if g['victory']) / n
        lo, hi = wilson(sum(1 for g in done if g['victory']), n)

        # reward ~ 步序 Pearson r
        xs = list(range(n))
        ys = [g['reward'] for g in done]
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
        dx = sum((x - mx) ** 2 for x in xs)
        dy = sum((y - my) ** 2 for y in ys)
        r = num / math.sqrt(dx * dy) if dx > 0 and dy > 0 else 0.0
        # 双侧 t 近似显著性（df=n-2）
        if abs(r) < 1.0 and n > 2:
            tstat = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
        else:
            tstat = 0.0

        print(f"胜率={wr:.3f} CI95={lo:.3f}..{hi:.3f}")
        print(f"reward: 前1/3={r_first:.3f} 后1/3={r_last:.3f} 差={r_last - r_first:+.3f}")
        print(f"loss(-logπ): 前1/3={-lp_first:.3f} 后1/3={-lp_last:.3f} 差={(-lp_last) - (-lp_first):+.3f}")
        print(f"熵: 前1/3={ent_first:.3f} 后1/3={ent_last:.3f}")
        print(f"gnorm: 前1/3={gn_first:.5f} 后1/3={gn_last:.5f}")
        print(f"reward~步序 Pearson r={r:+.3f} (t={tstat:+.2f}, n={n})")
        print(f"最终 w={[round(x, 4) for x in w]}")
        print('=================================================')

        summary = {
            'mode': 'W_ZERO' if args.w_zero else 'TRAIN',
            'games': len(games), 'done': n, 'winRate': wr, 'ci': [lo, hi],
            'rFirst': r_first, 'rLast': r_last, 'rDiff': r_last - r_first,
            'lpFirst': -lp_first, 'lpLast': -lp_last, 'lpDiff': (-lp_last) - (-lp_first),
            'entFirst': ent_first, 'entLast': ent_last,
            'gnFirst': gn_first, 'gnLast': gn_last,
            'pearsonR': r, 'tstat': tstat, 'w': w, 'baseline': baseline,
        }
        tag = 'zero' if args.w_zero else 'train'
        with open(os.path.join(args.out, f'p101_probe_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump({'summary': summary, 'games': games}, f, ensure_ascii=False, indent=1)
    else:
        print('[汇总] 完成局数不足，不产出探针结论')


if __name__ == '__main__':
    main()
