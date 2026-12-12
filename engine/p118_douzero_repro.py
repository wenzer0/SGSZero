# -*- coding: utf-8 -*-
"""
engine/p118_douzero_repro.py —— DouZero(ICML2021) + PerfectDou(NeurIPS2022) 最小复现

两个真杠杆（用户 P118 件2）：
  ① 动作特征化：7 维手工 φ → **每张牌 4×15 one-hot（60 维）**；动作表示进网络，
     p(a)=softmax(f([state_repr, action_repr_i]))
  ② PTIE：**critic 喂完美信息（对手手牌）、actor 只喂公开信息**；训练用完美信息，
     部署/评估不用。critic 仅作 baseline，不是模仿标签。
  reward：保持 DouZero 式稀疏 ±1（不加 dense）。

载体：Python engine/mode_doudizhu.py（DoudizhuGame + RuleAI），动作=单张牌（三国杀无组合出牌）。

用法：
  .venv/Scripts/python.exe engine/p118_douzero_repro.py --games 10000 --evals 120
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
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS

SUITS = ('spade', 'heart', 'club', 'diamond')
CARD_DIM = 60           # 4 × 15
STATE_DIM = CARD_DIM + 5
PERFECT_EXTRA = CARD_DIM * 2   # 两名对手手牌


def card_onehot(c):
    v = np.zeros(CARD_DIM, dtype=np.float32)
    si = SUITS.index(c.suit) if c.suit in SUITS else 0
    n = getattr(c, 'number', 1) or 1
    ni = min(14, max(0, int(n) - 1))
    v[si * 15 + ni] = 1.0
    return v


def hand_onehot(hand):
    v = np.zeros(CARD_DIM, dtype=np.float32)
    for c in hand:
        v += card_onehot(c)
    return v / max(1.0, float(len(hand)))


def state_repr(game, p):
    """公开信息：own 手牌 one-hot 均值 + [hp比, 手牌数, 牌堆, 回合, 对手数]"""
    extra = np.array([
        p.hp / max(1.0, float(p.maxHp)),
        len(p.hand) / 10.0,
        len(game.pile) / 100.0,
        (game.roundNumber or 0) / 20.0,
        len([q for q in game.alive_players() if q is not p]) / 3.0,
    ], dtype=np.float32)
    return np.concatenate([hand_onehot(p.hand), extra])


def state_repr_perfect(game, p):
    """PTIE critic 用：公开信息 + 两名对手手牌 one-hot（训练专用）"""
    base = state_repr(game, p)
    parts = [base]
    cnt = 0
    for q in game.alive_players():
        if q is p:
            continue
        if cnt >= 2:
            break
        parts.append(hand_onehot(q.hand))
        cnt += 1
    while cnt < 2:
        parts.append(np.zeros(CARD_DIM, dtype=np.float32))
        cnt += 1
    return np.concatenate(parts)


def legal_actions(game, p):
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


class Actor(nn.Module):
    """公开信息 actor：f([state, action]) → Q"""

    def __init__(self, hidden=128):
        super().__init__()
        inp = STATE_DIM + CARD_DIM
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, s, a):
        n = a.shape[0]
        return self.net(torch.cat([s.unsqueeze(0).expand(n, -1), a], dim=1)).squeeze(1)


class Critic(nn.Module):
    """PTIE critic：完美信息（含对手手牌）+ action → V"""

    def __init__(self, hidden=128):
        super().__init__()
        inp = STATE_DIM + PERFECT_EXTRA + CARD_DIM
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, s, a):
        n = a.shape[0]
        return self.net(torch.cat([s.unsqueeze(0).expand(n, -1), a], dim=1)).squeeze(1)


class Policy(RuleAI):
    def __init__(self, rng=None, actor=None, critic=None, explore=True, temp=1.0,
                 target_seat=0, trace=None):
        super().__init__(rng=rng)
        self.actor, self.critic = actor, critic
        self.explore = explore
        self.temp = temp
        self.target_seat = target_seat
        self.trace = trace if trace is not None else []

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
        sp = torch.tensor(state_repr_perfect(game, p), dtype=torch.float32)
        self.trace.append({
            's': state_repr(game, p),
            'sp': state_repr_perfect(game, p),
            'acts': np.stack([card_onehot(c) for c, _ in acts]),
            'chosen': idx,
            'lp': float(torch.log_softmax(q / max(self.temp, 1e-6), dim=0)[idx].item()),
            'identity': getattr(p, 'identity', None),
        })
        card, targets = acts[idx]
        self._play(game, p, ([card], None), targets)
        return True


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def train(args, actor, critic):
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr)
    log = []
    t0 = time.time()
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        trace = []
        pol = Policy(rng=rng, actor=actor, critic=critic, explore=True, temp=args.temp, trace=trace)
        game = DoudizhuGame(rng=rng, strat=pol, mode='binglin')
        res = game.run_full_game(max_rounds=200)
        winner = res.get('winner')
        if not trace:
            continue
        # 整局稀疏 ±1（DouZero 口径），按决策者阵营
        R = None
        for tr in trace:
            ident = tr['identity']
            R = 0.0 if (winner is None or ident is None) else (1.0 if winner == ident else -1.0)
            lps, vs = [], []
        # 简化：所有 trace 同一 R（同一局同一座位）
        ident = trace[0]['identity']
        R = 0.0 if (winner is None or ident is None) else (1.0 if winner == ident else -1.0)
        loss_a_sum = 0.0; loss_c_sum = 0.0; n = 0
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
            loss_a_sum += float(loss_a.item()); loss_c_sum += float(loss_c.item()); n += 1
        if (i + 1) % 200 == 0 or i == args.games - 1:
            la = loss_a_sum / max(1, n); lc = loss_c_sum / max(1, n)
            print(f'[train] {i+1}/{args.games} loss_actor={la:.4f} loss_critic={lc:.4f} '
                  f'{(time.time()-t0)/max(1,i+1):.3f}s/g', flush=True)
            log.append({'i': i + 1, 'loss_a': la, 'loss_c': lc})
    return log


def evaluate(args, actor, games=120, seed_start=0, temp=0.0):
    rows = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        pol = Policy(rng=rng, actor=actor, critic=None, explore=(temp > 0), temp=temp, target_seat=0)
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
    ap.add_argument('--games', type=int, default=10000)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--evals', type=int, default=120)
    ap.add_argument('--eval-seed-start', type=int, default=900000, dest='eval_seed_start')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)

    actor = Actor(); critic = Critic()
    print(f'[init] actor params={sum(p.numel() for p in actor.parameters())} '
          f'critic params={sum(p.numel() for p in critic.parameters())} '
          f'STATE_DIM={STATE_DIM} CARD_DIM={CARD_DIM}', flush=True)
    # 冒烟：一行自证（动作表示 60 维 one-hot、critic 输入含对手手牌）
    print(f'[shape] actor_in={STATE_DIM + CARD_DIM} critic_in={STATE_DIM + PERFECT_EXTRA + CARD_DIM}', flush=True)

    # 门禁：随机初始化 actor（未训练）能跑完整局
    r0 = evaluate(args, actor, games=5, seed_start=0)
    print(f"[gate] 随机初始化 actor 5 局: done {r0['done']}/{r0['games']} 胜 {r0['won']}", flush=True)

    log = train(args, actor, critic)
    actor.eval()
    res = evaluate(args, actor, games=args.evals, seed_start=args.eval_seed_start)
    print(f"[eval] {res['won']}/{res['done']} = {res['winRate']:.3f} CI {res['ci'][0]:.3f}..{res['ci'][1]:.3f} "
          f"zhu {res['zhu']['won']}/{res['zhu']['n']} fan {res['fan']['won']}/{res['fan']['n']}", flush=True)
    out = {'config': vars(args), 'log': log, 'eval': res,
           'shape': {'stateDim': STATE_DIM, 'cardDim': CARD_DIM, 'actorIn': STATE_DIM + CARD_DIM,
                     'criticIn': STATE_DIM + PERFECT_EXTRA + CARD_DIM}}
    with open(os.path.join(args.out, 'p118_repro.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    torch.save(actor.state_dict(), os.path.join(args.out, 'p118_actor.pt'))
    torch.save(critic.state_dict(), os.path.join(args.out, 'p118_critic.pt'))
    print('saved p118_repro.json / p118_actor.pt / p118_critic.pt')


if __name__ == '__main__':
    main()
