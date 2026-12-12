# -*- coding: utf-8 -*-
"""
engine/p104_advantage.py —— 动作级 advantage 诊断（P103 裁定件2）

问题：在 P103 同批状态上枚举合法动作，用价值函数预测每个动作执行后的局面价值，
      测 advantage spread 是否有区分力、方向是否与真实胜负一致。
分层：按决策点在局中位置（早/中期单独看，排除晚期事后信号）。

做法：
  1) 用 P103 同款特征+标签训练价值函数 V(state)（监督：该玩家阵营最终获胜）
  2) 在对局中，对每个决策点 deepcopy 引擎、枚举合法动作、逐个真实执行 → 提特征 → V 打分
  3) spread = max(V_a) - min(V_a)；分层统计；并用 Monte Carlo counterfactual 检验方向一致性
     （样例决策点：每动作 rollout 若干次，看 V 排序与实际胜率排序是否一致）

用法：
  .venv/Scripts/python.exe engine/p104_advantage.py --train-games 2000 --diag-games 300 --cf-points 60
"""
import argparse
import copy
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p103_value_diag import feats_for, build_dataset, train_eval, LR


def train_value(train_games, out_dir):
    print(f'[V] 训练价值函数：{train_games} 局标注集...', flush=True)
    rows, wins = build_dataset(train_games, 0)
    X = torch.tensor([r['f'] for r in rows], dtype=torch.float32)
    y = torch.tensor([r['y'] for r in rows], dtype=torch.float32)
    mu = X.mean(0, keepdim=True)
    sd = X.std(0, keepdim=True) + 1e-6
    Xn = (X - mu) / sd
    model = LR(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(300):
        opt.zero_grad()
        loss = lossf(model(Xn), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pr = torch.sigmoid(model(Xn)).numpy()
    from engine.p103_value_diag import auc_score
    auc = auc_score(y.numpy(), pr)
    print(f'[V] 训练完成 auc(train)={auc:.4f} samples={len(rows)}', flush=True)
    torch.save({'sd': model.state_dict(), 'mu': mu, 'sdv': sd, 'dim': X.shape[1]},
               os.path.join(out_dir, 'p104_value.pt'))
    return model, mu, sd


def load_value(path):
    ck = torch.load(path, map_location='cpu')
    m = LR(ck['dim'])
    m.load_state_dict(ck['sd'])
    m.eval()
    return m, ck['mu'], ck['sdv']


def v_of(model, mu, sdv, f):
    with torch.no_grad():
        x = (torch.tensor(f, dtype=torch.float32).unsqueeze(0) - mu) / sdv
        return float(torch.sigmoid(model(x)).item())


def legal_actions(game, p):
    """枚举合法动作：返回 [(card, [targets]), ...]（与策略同口径）。"""
    from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS
    out = []
    for c in list(p.hand):
        try:
            ok = game.can_use(p, c, [], as_card=c)
            ok = ok[0] if isinstance(ok, tuple) else ok
        except Exception:
            ok = True
        if not ok:
            continue
        n = getattr(c, 'name', '')
        targets = []
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            cands = [q for q in game.alive_players() if q is not p]
            if not cands:
                continue
            if n == 'sha' and hasattr(p, 'inRange'):
                cands = [q for q in cands if p.inRange(q)]
                if not cands:
                    continue
            targets = cands[:1]
        if n == 'sha' and hasattr(game, 'sha_used_this_turn'):
            try:
                if game.sha_used_this_turn(p) >= game.sha_use_limit(p):
                    continue
            except Exception:
                pass
        out.append((c, targets))
    return out


class DiagPolicy(RuleAI):
    """规则 AI + 在每个决策点做动作级 advantage 诊断（不改变自身动作）。"""

    def __init__(self, rng=None, model=None, mu=None, sdv=None, rows=None,
                 max_points=8, gid=0):
        super().__init__(rng=rng)
        self.model, self.mu, self.sdv = model, mu, sdv
        self.rows = rows if rows is not None else []
        self.max_points = max_points
        self.gid = gid
        self.calls = 0

    def use_phase_action(self, game, p):
        if self.calls < self.max_points:
            self.calls += 1
            try:
                self._probe(game, p)
            except Exception as e:
                self.rows.append({'gid': self.gid, 'err': str(e)[:80]})
        return super().use_phase_action(self, game) if False else super().use_phase_action(game, p)

    def _probe(self, game, p):
        acts = legal_actions(game, p)
        if len(acts) < 2:
            return
        seat = getattr(p, 'seat', 0)
        vals = []
        for (card, targets) in acts[:6]:
            try:
                g2 = copy.deepcopy(game)
                p2 = [q for q in g2.players if getattr(q, 'seat', -1) == seat][0]
                c2 = None
                for cc in p2.hand:
                    if cc.name == card.name and cc.number == card.number and cc.suit == card.suit:
                        c2 = cc
                        break
                if c2 is None:
                    continue
                t2 = []
                for tt in targets:
                    for q in g2.players:
                        if getattr(q, 'seat', -1) == getattr(tt, 'seat', -2):
                            t2.append(q)
                            break
                g2.use_card(p2, c2, t2, as_card=c2)
                v = v_of(self.model, self.mu, self.sdv, feats_for(g2, p2))
                vals.append(v)
            except Exception:
                continue
        if len(vals) < 2:
            return
        spread = max(vals) - min(vals)
        self.rows.append({
            'gid': self.gid, 'round': game.roundNumber,
            'phase': self.calls, 'n': len(vals),
            'spread': spread, 'vmin': min(vals), 'vmax': max(vals),
            'vmean': sum(vals) / len(vals),
            'identity': getattr(p, 'identity', None),
        })


def run_diag(games, model, mu, sdv, seed_start=0, max_points=8):
    rows = []
    wins = {'zhu': 0, 'fan': 0, None: 0}
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        pol = DiagPolicy(rng=rng, model=model, mu=mu, sdv=sdv, rows=rows,
                         max_points=max_points, gid=i)
        game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
        res = game.run_full_game(max_rounds=200)
        wins[res.get('winner')] += 1
    return rows, wins


def counterfactual_check(model=None, mu=None, sdv=None, points=60, rollouts=3, seed_start=5000):
    """方向一致性：抽查决策点，各动作 rollout 多次看实际胜率排序 vs V 排序。"""
    from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS
    rows = []
    collected = 0
    gi = 0
    while collected < points and gi < points * 40:
        seed = seed_start + gi
        gi += 1
        rng = random.Random(seed)
        holder = {}

        class Cap(RuleAI):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)

            def use_phase_action(self, game, p):
                if 'snap' not in holder:
                    acts = legal_actions(game, p)
                    if len(acts) >= 2:
                        holder['snap'] = (copy.deepcopy(game), getattr(p, 'seat', 0), acts)
                return super().use_phase_action(game, p)

        g = DoudizhuGame(rng=rng, strat=Cap(rng=rng), mode='binglin')
        g.run_full_game(max_rounds=200)
        snap = holder.get('snap')
        if not snap:
            continue
        g0, seat, acts = snap
        ident = None
        for q in g0.players:
            if getattr(q, 'seat', -1) == seat:
                ident = getattr(q, 'identity', None)
                break
        if ident is None:
            continue
        # 每个动作 rollout
        per_action = []
        for (card, targets) in acts[:4]:
            won = 0
            for r in range(rollouts):
                gg = copy.deepcopy(g0)
                pp = [q for q in gg.players if getattr(q, 'seat', -1) == seat][0]
                c2 = None
                for cc in pp.hand:
                    if cc.name == card.name and cc.number == card.number and cc.suit == card.suit:
                        c2 = cc
                        break
                if c2 is None:
                    continue
                t2 = []
                for tt in targets:
                    for q in gg.players:
                        if getattr(q, 'seat', -1) == getattr(tt, 'seat', -2):
                            t2.append(q)
                            break
                try:
                    gg.use_card(pp, c2, t2, as_card=c2)
                except Exception:
                    continue
                # 用规则 AI 续完（替换 strat 为 RuleAI）
                gg.strat = RuleAI(rng=random.Random(seed * 7 + r))
                try:
                    res = gg.run_full_game(max_rounds=200)
                except Exception:
                    continue
                if res.get('winner') == ident:
                    won += 1
            vv = None
            try:
                g2 = copy.deepcopy(g0)
                p2 = [q for q in g2.players if getattr(q, 'seat', -1) == seat][0]
                c2 = None
                for cc in p2.hand:
                    if cc.name == card.name and cc.number == card.number and cc.suit == card.suit:
                        c2 = cc
                        break
                t2 = []
                for tt in targets:
                    for q in g2.players:
                        if getattr(q, 'seat', -1) == getattr(tt, 'seat', -2):
                            t2.append(q)
                            break
                if c2 is not None:
                    g2.use_card(p2, c2, t2, as_card=c2)
                    vv = v_of(model, mu, sdv, feats_for(g2, p2))
            except Exception:
                vv = None
            per_action.append({'card': f'{card.name}{card.number}', 'winRate': won / rollouts, 'v': vv})
        if len(per_action) >= 2:
            rows.append({'seed': seed, 'identity': ident, 'actions': per_action})
            collected += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-games', type=int, default=2000, dest='train_games')
    ap.add_argument('--diag-games', type=int, default=300, dest='diag_games')
    ap.add_argument('--max-points', type=int, default=8, dest='max_points')
    ap.add_argument('--cf-points', type=int, default=40, dest='cf_points')
    ap.add_argument('--cf-rollouts', type=int, default=3, dest='cf_rollouts')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(7)

    vpath = os.path.join(args.out, 'p104_value.pt')
    if os.path.exists(vpath):
        model, mu, sdv = load_value(vpath)
        print('[V] 复用已训练价值函数', flush=True)
    else:
        model, mu, sdv = train_value(args.train_games, args.out)

    print(f'[diag] 动作级 advantage 诊断：{args.diag_games} 局（每局前 {args.max_points} 个出牌点）...', flush=True)
    rows, wins = run_diag(args.diag_games, model, mu, sdv, max_points=args.max_points)
    ok = [r for r in rows if 'spread' in r]
    err = [r for r in rows if 'err' in r]
    print(f'[diag] 决策点样本={len(ok)} 失败={len(err)}  地主胜={wins["zhu"]} 农民胜={wins["fan"]}')
    if not ok:
        print('[diag] 无样本，终止')
        return
    spreads = np.array([r['spread'] for r in ok])
    print(f'[diag] spread 均值={spreads.mean():.4f} 中位={np.median(spreads):.4f} '
          f'std={spreads.std():.4f} max={spreads.max():.4f}')
    for th in (0.02, 0.05, 0.10):
        frac = float((spreads > th).mean())
        print(f'[diag] spread>{th:.2f} 占比={frac:.3f}')

    # 分层：按 round（局中位置）
    rounds = np.array([r['round'] for r in ok])
    try:
        q1, q2 = np.percentile(rounds, [33, 66])
    except Exception:
        q1 = q2 = rounds.mean()
    layers = {'early': rounds <= q1, 'mid': (rounds > q1) & (rounds <= q2), 'late': rounds > q2}
    print('\n===== 分层 spread（按 round 三分位，排除晚期事后信号）=====')
    layer_stats = {}
    for name, mask in layers.items():
        if mask.sum() == 0:
            continue
        s = spreads[mask]
        st = {'n': int(mask.sum()), 'mean': float(s.mean()), 'median': float(np.median(s)),
              'frac_gt_0.05': float((s > 0.05).mean())}
        layer_stats[name] = st
        print(f"  {name}: n={st['n']} spread均值={st['mean']:.4f} 中位={st['median']:.4f} "
              f"spread>0.05占比={st['frac_gt_0.05']:.3f}")

    # 方向一致性（Monte Carlo counterfactual）
    print(f'\n[cf] 方向一致性抽查 {args.cf_points} 个决策点（每动作 {args.cf_rollouts} 次 rollout）...', flush=True)
    cf = counterfactual_check(model=model, mu=mu, sdv=sdv, points=args.cf_points,
                              rollouts=args.cf_rollouts)
    usable = [c for c in cf if len(set(a['winRate'] for a in c['actions'])) > 1]
    print(f'[cf] 有效样本（动作间实际胜率有差）={len(usable)}/{len(cf)}')
    cf_rates = [len(set(a["winRate"] for a in c["actions"])) > 1 for c in cf]
    print(f'[cf] 实际胜率有区分比例={float(np.mean(cf_rates)) if cf else 0:.3f}')
    # 排序一致性：V 最高的动作，其实际胜率是否也最高
    agree = 0
    tot = 0
    detail = []
    for c in cf:
        acts = [a for a in c['actions'] if a.get('v') is not None]
        if len(acts) < 2:
            continue
        rates = [a['winRate'] for a in acts]
        if len(set(rates)) < 2:
            continue
        tot += 1
        best_v = max(acts, key=lambda a: a['v'])['card']
        best_r = max(acts, key=lambda a: a['winRate'])['card']
        okk = (best_v == best_r)
        agree += 1 if okk else 0
        detail.append({'seed': c['seed'], 'bestByV': best_v, 'bestByWin': best_r, 'agree': okk})
    print(f'[cf] 排序一致性（V最高动作 = 实际胜率最高动作）：{agree}/{tot}')
    cf_agree, cf_tot, cf_detail = agree, tot, detail

    summary = {
        'diagGames': args.diag_games, 'points': len(ok), 'errors': len(err),
        'spreadMean': float(spreads.mean()), 'spreadMedian': float(np.median(spreads)),
        'spreadStd': float(spreads.std()), 'spreadMax': float(spreads.max()),
        'fracGt005': float((spreads > 0.05).mean()),
        'layers': layer_stats,
        'cf': {'points': len(cf), 'withDifferentRates': int(sum(cf_rates)),
               'usable': len(usable), 'rankAgree': cf_agree, 'rankTotal': cf_tot,
               'rankDetail': cf_detail,
               'detail': [{k: v for k, v in c.items() if k != 'actions'} | {'actions': c['actions']}
                          for c in cf[:20]]},
    }
    with open(os.path.join(args.out, 'p104_advantage.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print('\nsaved p104_advantage.json')


if __name__ == '__main__':
    main()
