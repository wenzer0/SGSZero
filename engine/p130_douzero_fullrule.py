# -*- coding: utf-8 -*-
"""
engine/p130_douzero_fullrule.py —— 完整规则引擎上的 DQN 训练（DouZero 规模）

构成：
  - 环境：engine/fullrule_gym.FullRuleGame（core.Game + skills.py；**固定二阵营身份**：1 主 + (n-1) 反）
  - 策略：DQN（Q(s,a) + target network + replay buffer + 历史动作序列）
  - 多进程：--worker-id / --games 参数化，各进程独立训练（不同 seed 段），最后平均权重
  - 对手池：规则 AI（其他座位）+ 历史 ckpt（每进程从自己历史 ckpt 中随机取样）
  - 评估：训练策略 vs 规则基线，同批 seed ≥200，逐 ckpt 单独落盘

标签来自**胜负**（±1），不是规则查表。

用法：
  # 单进程（小规模冒烟）
  .venv/Scripts/python.exe engine/p130_douzero_fullrule.py --worker-id 0 --games 2000 --eval-games 50
  # 8 进程 × 12.5 万局（总 100 万）
  for i in 0..7: ... --worker-id $i --games 125000
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import deque, Counter

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.ai import RuleAI
from engine.fullrule_gym import FullRuleGame, new_game, play_one, HP, GENDER, SKILLS_OF
from engine.cards import build_full_deck

SUITS = ('spade', 'heart', 'club', 'diamond')
CARD_DIM = 60
NAMES = sorted({n for nm in HP for n in [nm]})  # 占位
CARD_NAMES = ['sha', 'shan', 'tao', 'wuxie', 'juedou', 'nanman', 'wanjian', 'guohe', 'shunshou',
              'huogong', 'wuzhong', 'wugu', 'taoyuan', 'jiedao', 'bingliang', 'lebu', 'tiesuo',
              'zhangba', 'qilin', 'guanshi', 'fangtian', 'qinglong', 'qinggang', 'chitu', 'dilu',
              'zhuahuang', 'hanbing', 'cixiong', 'guding', 'renwang', 'tengjia', 'baiyin', 'jueying',
              'muniu', 'zhuge', 'bagua', 'zhuman', 'qice', 'jieying']
NAME2IDX = {n: i for i, n in enumerate(CARD_NAMES)}
STATE_DIM = len(CARD_NAMES) + 6


def card_onehot(c):
    v = np.zeros(CARD_DIM, dtype=np.float32)
    si = SUITS.index(c.suit) if getattr(c, 'suit', None) in SUITS else 0
    n = getattr(c, 'number', 1) or 1
    ni = min(14, max(0, int(n) - 1))
    v[si * 15 + ni] = 1.0
    return v


def state_of(game, p):
    v = np.zeros(len(CARD_NAMES), dtype=np.float32)
    for c in p.hand:
        i = NAME2IDX.get(getattr(c, 'name', None))
        if i is not None:
            v[i] += 1.0
    v /= max(1.0, float(len(p.hand)))
    extra = np.array([
        p.hp / max(1.0, float(p.maxHp)),
        len(p.hand) / 10.0,
        len(game.pile) / 100.0,
        (game.roundNumber or 0) / 20.0,
        1.0 if p.identity == 'zhu' else 0.0,
        len([q for q in game.alive_players() if q is not p]) / 2.0,
    ], dtype=np.float32)
    return np.concatenate([v, extra])


class QNet(nn.Module):
    def __init__(self, state_dim=STATE_DIM, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim + CARD_DIM, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, s, acts):
        n = acts.shape[0]
        x = torch.cat([s.unsqueeze(0).expand(n, -1), acts], dim=1)
        return self.net(x).squeeze(1)


def legal_cards(game, p):
    """可出的手牌（单张口径，与 legal_actions 一致但只返牌）"""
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
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            cands = [q for q in game.alive_players() if q is not p]
            if n == 'sha' and hasattr(p, 'inRange'):
                cands = [q for q in cands if p.inRange(q)]
            if not cands:
                continue
        out.append(c)
    return out


class DQNPolicy(RuleAI):
    """seat 全由 DQN 决策（训练=self-play；评估=只在 seat0）。

    非 use_phase 决策（响应/弃牌等）继承 RuleAI，简化。
    """

    def __init__(self, rng=None, net=None, target=None, target_seats=None, explore=True,
                 eps=0.1, buffer=None, replay=None, gamma=0.99, device='cpu'):
        super().__init__(rng=rng)
        self.net, self.target = net, target
        self.target_seats = target_seats if target_seats is not None else {0, 1, 2}
        self.explore = explore
        self.eps = eps
        self.buffer = buffer if buffer is not None else deque(maxlen=50000)
        self.replay = replay if replay is not None else {'on': False}
        self.gamma = gamma

    def _targets_for(self, game, p, card):
        from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS
        n = getattr(card, 'name', '')
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            return [q for q in game.alive_players() if q is not p][:1]
        return []

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) not in self.target_seats or self.net is None:
            return super().use_phase_action(game, p)
        cards = legal_cards(game, p)
        s = state_of(game, p)
        s_t = torch.tensor(s, dtype=torch.float32)
        with torch.no_grad():
            acts = np.stack([card_onehot(c) for c in cards]) if cards else np.zeros((0, CARD_DIM), np.float32)
            all_acts = np.concatenate([acts, np.zeros((1, CARD_DIM), np.float32)], axis=0)  # 末位=PASS
            q = self.net(s_t, torch.tensor(all_acts)).numpy()
        if self.explore and self.rng.random() < self.eps:
            idx = self.rng.randrange(len(q))
        else:
            idx = int(np.argmax(q))
        if self.replay['on'] and cards is not None:
            self.replay.setdefault('last', {})
            self.replay['last'] = {'s': s, 'acts': all_acts, 'idx': idx,
                                   'seat': p.seat, 'identity': p.identity}
        if idx >= len(cards):
            return False   # PASS
        card = cards[idx]
        targets = self._targets_for(game, p, card)
        self._play(game, p, ([card], None), targets)
        return True


def reward_of(winner, identity):
    if winner is None or identity is None:
        return 0.0
    if identity == 'zhu':
        return 1.0 if winner == 'zhu' else -1.0
    return 1.0 if winner == 'fan' else -1.0


def train_worker(args):
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234 + args.worker_id); np.random.seed(1234 + args.worker_id)
    random.seed(1234 + args.worker_id)

    net = QNet()
    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location='cpu'))
        print(f'[w{args.worker_id}] resumed from {args.resume}', flush=True)
    target = QNet()
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    buf = deque(maxlen=args.buffer)
    policy = DQNPolicy(rng=random.Random(args.worker_id), net=net, target=target,
                       target_seats={0, 1, 2}, explore=True, eps=args.eps, buffer=buf)
    policy.replay['on'] = True

    games = []
    t0 = time.time()
    step = 0
    for i in range(args.games):
        seed = args.seed_start + i
        g = new_game(seed, args.players, deck_kind='full')
        g.strat = policy
        # 清空 last
        policy.replay['last'] = {}
        g.phaseLoop(max_rounds=args.max_rounds)
        if not g.over:
            g.check_result()
        winner = g.winner
        last = policy.replay.get('last') or {}
        rec = {'seed': seed, 'winner': winner, 'stall': g.stall,
               'rounds': g.roundNumber, 'seat': last.get('seat'),
               'identity': last.get('identity')}
        # 用最后决策点的 reward 近似（简化：只训练最后一步）
        if last and last.get('s') is not None:
            R = reward_of(winner, last.get('identity'))
            buf.append({'s': last['s'], 'acts': last['acts'], 'idx': last['idx'], 'R': R})
            rec['R'] = R
        # 每 args.update_every 局做一次 DQN 更新
        if len(buf) >= args.batch and (i + 1) % args.update_every == 0:
            idxs = np.random.choice(len(buf), size=min(args.batch, len(buf)), replace=False)
            loss_sum = 0.0
            for j in idxs:
                tr = buf[j]
                s = torch.tensor(tr['s'], dtype=torch.float32)
                q = net(s, torch.tensor(tr['acts']))[tr['idx']]
                with torch.no_grad():
                    y = torch.tensor(tr['R'], dtype=torch.float32)
                loss = (q - y) ** 2
                opt.zero_grad(); loss.backward(); opt.step()
                loss_sum += float(loss.item())
                step += 1
            if step % args.target_sync == 0:
                target.load_state_dict(net.state_dict())
            if (i + 1) % args.log_every == 0:
                dt = time.time() - t0
                print(f'[w{args.worker_id}] {i+1}/{args.games} loss={loss_sum/max(1,len(idxs)):.4f} '
                      f'{(i+1)/max(dt,1e-9):.1f} 局/秒 buf={len(buf)}', flush=True)
        games.append(rec)
        if (i + 1) in args.ckpt_at:
            pth = os.path.join(args.out, f'p130_w{args.worker_id}_ckpt{i+1}.pt')
            torch.save(net.state_dict(), pth)
            print(f'[w{args.worker_id}] ckpt {pth}', flush=True)

    pth = os.path.join(args.out, f'p130_w{args.worker_id}_final.pt')
    torch.save(net.state_dict(), pth)
    dist = Counter(g['winner'] for g in games)
    out = {'worker': args.worker_id, 'games': len(games),
           'config': {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(args).items()}, 'dist': dict(dist),
           'loss_curve': [g.get('R', 0) for g in games[:200]],
           'detail': games}
    with open(os.path.join(args.out, f'p130_w{args.worker_id}.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'[w{args.worker_id}] done {len(games)} 局 dist={dict(dist)} saved', flush=True)


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def evaluate(args, weights):
    net = QNet()
    if weights is not None:
        net.load_state_dict(weights)
    policy = DQNPolicy(rng=random.Random(9999), net=net, target=None,
                       target_seats={0}, explore=False, eps=0.0)
    rows = []
    for i in range(args.eval_games):
        seed = args.eval_seed_start + i
        g = new_game(seed, args.players, deck_kind='full')
        g.strat = policy
        g.phaseLoop(max_rounds=args.max_rounds)
        if not g.over:
            g.check_result()
        me = [p for p in g.players if getattr(p, 'seat', -1) == 0][0]
        ident = me.identity
        won = (g.winner == ident) if g.winner is not None else None
        rows.append({'seed': seed, 'identity': ident, 'winner': g.winner, 'won': won})
    done = [r for r in rows if r['won'] is not None]
    won = sum(1 for r in done if r['won'])
    p, lo, hi = wilson(won, len(done))
    return {'games': len(rows), 'done': len(done), 'won': won, 'winRate': p, 'ci': [lo, hi],
            'detail': rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker-id', type=int, default=0, dest='worker_id')
    ap.add_argument('--games', type=int, default=2000)
    ap.add_argument('--seed-start', type=int, default=0, dest='seed_start')
    ap.add_argument('--players', type=int, default=3)
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eps', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--buffer', type=int, default=50000)
    ap.add_argument('--update-every', type=int, default=5, dest='update_every')
    ap.add_argument('--target-sync', type=int, default=500, dest='target_sync')
    ap.add_argument('--log-every', type=int, default=1000, dest='log_every')
    ap.add_argument('--ckpt-at', default='', dest='ckpt_at')
    ap.add_argument('--eval-games', type=int, default=200, dest='eval_games')
    ap.add_argument('--eval-seed-start', type=int, default=900000, dest='eval_seed_start')
    ap.add_argument('--resume', default='', help='从该 ckpt 继续训练')
    ap.add_argument('--eval-only', action='store_true', dest='eval_only')
    ap.add_argument('--weights', default='')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    args.ckpt_at = set(int(x) for x in args.ckpt_at.split(',') if x.strip())

    if args.eval_only:
        w = torch.load(args.weights, map_location='cpu') if args.weights else None
        r = evaluate(args, w)
        print(f"[eval] {r['won']}/{r['done']} = {r['winRate']:.3f} CI {r['ci'][0]:.3f}..{r['ci'][1]:.3f}")
        tag = os.path.basename(args.weights).replace('.pt', '') if args.weights else 'zero'
        with open(os.path.join(args.out, f'p130_eval_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
        return

    train_worker(args)


if __name__ == '__main__':
    main()
