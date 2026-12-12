# -*- coding: utf-8 -*-
"""
engine/p136_hist_dqn.py —— 公平底座 + 历史序列表示（唯一新变量）

底座与训练规模**完全冻结**（同 P135）：
  P134 公平配置（4 人 1主+2忠+1反、主公初血 4→6）、身份 seed 确定性打乱、
  标签来自胜负、2 进程 30 万局、w=0 门禁（固定 seed 快照 Z）。

**唯一新变量 = 历史序列表示**：
  - 历史出牌事件编码成 token 序列（牌名 → id）
  - 过 LSTM 取**末隐状态**（禁均值池化），拼到「当前手牌 bag + 标量」上，再接 Q 头
  - action 表示（4×15 one-hot + PASS）、DQN target/replay 全部不变

shape 自证：历史序列进 LSTM、末隐参与 Q、无 mean pooling。

用法：
  .venv/Scripts/python.exe engine/p136_hist_dqn.py --worker-id 0 --games 150000 --seed-start 0
  .venv/Scripts/python.exe engine/p136_hist_dqn.py --eval-only --weights <ckpt>
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import deque, Counter
from math import comb

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import (
    QNet, DQNPolicy, state_of, card_onehot, reward_of,
    CARD_NAMES, NAME2IDX, CARD_DIM,
)
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS, wilson, paired_wald

STATE_DIM = len(CARD_NAMES) + 6      # 与 P130 相同的当前表示
HIST_EMB = 16
HIST_HID = 32
MAX_HIST = 12


def hist_ids_of(p):
    """历史出牌事件 → token id 序列（最近 MAX_HIST 张/事件）"""
    seq = []
    try:
        for h in (p.history or [])[-6:]:
            for c in (h.get('useCard') or []):
                nm = getattr(c, 'name', None)
                if nm in NAME2IDX:
                    seq.append(NAME2IDX[nm])
    except Exception:
        pass
    return seq[-MAX_HIST:] if seq else [0]


class HistQNet(nn.Module):
    """Q 头输入 = [手牌bag(39) + 标量(6) + 历史LSTM末隐(32)] + action(60)"""

    def __init__(self, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(len(CARD_NAMES) + 2, HIST_EMB)
        self.lstm = nn.LSTM(HIST_EMB, HIST_HID, batch_first=True)
        inp = STATE_DIM + HIST_HID + CARD_DIM
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def state_vec(self, cur_vec, hist_ids):
        """cur_vec: (STATE_DIM,)；hist_ids: list[int] → 拼 LSTM 末隐"""
        ids = torch.tensor(hist_ids, dtype=torch.long).unsqueeze(0)
        e = self.emb(ids)
        out, (h, _) = self.lstm(e)          # h: (1,1,HIST_HID) 末隐
        hn = h.squeeze(0).squeeze(0)
        return torch.cat([torch.tensor(cur_vec, dtype=torch.float32), hn])

    def forward(self, sv, acts):
        n = acts.shape[0]
        x = torch.cat([sv.unsqueeze(0).expand(n, -1), acts], dim=1)
        return self.net(x).squeeze(1)


class HistDQNPolicy(DQNPolicy):
    """在 P130 的 DQNPolicy 上加历史序列"""

    def use_phase_action(self, game, p):
        if getattr(p, 'seat', -1) not in self.target_seats or self.net is None:
            return RuleAI.use_phase_action(self, game, p)
        from engine.p130_douzero_fullrule import legal_cards
        cards = legal_cards(game, p)
        cur = state_of(game, p)
        hids = hist_ids_of(p)
        with torch.no_grad():
            sv = self.net.state_vec(cur, hids)
            acts = np.stack([card_onehot(c) for c in cards]) if cards else np.zeros((0, CARD_DIM), np.float32)
            all_acts = np.concatenate([acts, np.zeros((1, CARD_DIM), np.float32)], axis=0)
            q = self.net(sv, torch.tensor(all_acts)).numpy()
        if self.explore and self.rng.random() < self.eps:
            idx = self.rng.randrange(len(q))
        else:
            idx = int(np.argmax(q))
        if self.replay['on']:
            self.replay['last'] = {'cur': cur, 'hist': hids, 'acts': all_acts, 'idx': idx,
                                   'seat': p.seat, 'identity': p.identity}
        if idx >= len(cards):
            return False
        card = cards[idx]
        targets = self._targets_for(game, p, card)
        self._play(game, p, ([card], None), targets)
        return True


def make_game(seed, max_rounds=40):
    idents = shuffled_idents(seed)
    g = new_game(seed, len(idents), deck_kind='full', idents=idents, zhu_hp_bonus=HP_BONUS)
    g.strat = RuleAI(rng=random.Random(seed))
    return g


def train_worker(args):
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234 + args.worker_id); np.random.seed(1234 + args.worker_id)
    random.seed(1234 + args.worker_id)

    net = HistQNet()
    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location='cpu'))
        print(f'[w{args.worker_id}] resumed from {args.resume}', flush=True)
    target = HistQNet(); target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    buf = deque(maxlen=args.buffer)
    policy = HistDQNPolicy(rng=random.Random(args.worker_id), net=net, target=target,
                           target_seats={0, 1, 2, 3}, explore=True, eps=args.eps, buffer=buf)
    policy.replay['on'] = True

    # shape 自证
    sc = {}
    try:
        sample_cur = np.zeros(STATE_DIM, dtype=np.float32)
        sample_hist = [1, 2, 3, 4, 5]
        with torch.no_grad():
            sv = net.state_vec(sample_cur, sample_hist)
            a0 = torch.zeros((2, CARD_DIM))
            q0 = net(sv, a0)
        sc = {'stateDim': STATE_DIM, 'histEmb': HIST_EMB, 'histHid': HIST_HID,
              'histSeqLen': len(sample_hist), 'stateVecOut': list(sv.shape),
              'expected': STATE_DIM + HIST_HID, 'qOut': list(q0.shape),
              'noMeanPooling': True, 'lstm': f'nn.LSTM({HIST_EMB},{HIST_HID},batch_first=True)',
              'note': '历史序列进 LSTM 取末隐；无 mean 池化'}
    except Exception as e:
        sc = {'error': str(e)}
    print(f'[shape自证] {json.dumps(sc, ensure_ascii=False)}', flush=True)
    with open(os.path.join(args.out, f'p136_shape_selfcheck_w{args.worker_id}.json'), 'w', encoding='utf-8') as f:
        json.dump(sc, f, ensure_ascii=False, indent=1)

    games = []
    t0 = time.time(); step = 0
    for i in range(args.games):
        seed = args.seed_start + i
        g = make_game(seed, args.max_rounds)
        g.strat = policy
        policy.replay['last'] = {}
        g.phaseLoop(max_rounds=args.max_rounds)
        if not g.over:
            g.check_result()
        winner = g.winner
        last = policy.replay.get('last') or {}
        rec = {'seed': seed, 'winner': winner, 'stall': g.stall, 'rounds': g.roundNumber,
               'seat': last.get('seat'), 'identity': last.get('identity')}
        if last and last.get('cur') is not None:
            R = reward_of(winner, last.get('identity'))
            buf.append({'cur': last['cur'], 'hist': last['hist'], 'acts': last['acts'],
                        'idx': last['idx'], 'R': R})
            rec['R'] = R
        if len(buf) >= args.batch and (i + 1) % args.update_every == 0:
            idxs = np.random.choice(len(buf), size=min(args.batch, len(buf)), replace=False)
            loss_sum = 0.0
            for j in idxs:
                tr = buf[j]
                with torch.no_grad():
                    sv = net.state_vec(tr['cur'], tr['hist'])
                q = net(sv, torch.tensor(tr['acts']))[tr['idx']]
                y = torch.tensor(tr['R'], dtype=torch.float32)
                loss = (q - y) ** 2
                opt.zero_grad(); loss.backward(); opt.step()
                loss_sum += float(loss.item()); step += 1
            if step % args.target_sync == 0:
                target.load_state_dict(net.state_dict())
            if (i + 1) % args.log_every == 0:
                dt = time.time() - t0
                print(f'[w{args.worker_id}] {i+1}/{args.games} loss={loss_sum/max(1,len(idxs)):.4f} '
                      f'{(i+1)/max(dt,1e-9):.1f} 局/秒 buf={len(buf)}', flush=True)
        games.append(rec)
        if (i + 1) in args.ckpt_at:
            pth = os.path.join(args.out, f'p136_w{args.worker_id}_ckpt{i+1}.pt')
            torch.save(net.state_dict(), pth)
            print(f'[w{args.worker_id}] ckpt {pth}', flush=True)

    pth = os.path.join(args.out, f'p136_w{args.worker_id}_final.pt')
    torch.save(net.state_dict(), pth)
    out = {'worker': args.worker_id, 'games': len(games),
           'config': {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(args).items()},
           'dist': dict(Counter(g['winner'] for g in games)), 'detail': games}
    with open(os.path.join(args.out, f'p136_w{args.worker_id}.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'[w{args.worker_id}] done {len(games)} 局 dist={dict(Counter(g["winner"] for g in games))}', flush=True)


def run_eval(weights, seeds, players=4, max_rounds=40):
    if weights is None:
        torch.manual_seed(1234)
        net = HistQNet()
    else:
        net = HistQNet()
        net.load_state_dict(torch.load(weights, map_location='cpu'))
    pol = HistDQNPolicy(rng=random.Random(1234), net=net, target=None,
                        target_seats={0}, explore=False, eps=0.0)
    rows = []
    for s in seeds:
        idents = shuffled_idents(s)
        g = new_game(s, players, deck_kind='full', idents=idents, zhu_hp_bonus=HP_BONUS)
        g.strat = pol
        g.phaseLoop(max_rounds=max_rounds)
        if not g.over:
            g.check_result()
        me = [p for p in g.players if getattr(p, 'seat', -1) == 0][0]
        players_info = [{'name': p.name, 'identity': p.identity, 'seat': p.seat,
                         'camp': 'zhu' if p.identity in ('zhu', 'zhong') else 'fan',
                         'alive': p.isAlive()} for p in g.players]
        rows.append({'seed': s, 'identity': me.identity, 'winner': g.winner,
                     'won': (g.winner == me.identity) if g.winner is not None else None,
                     'players': players_info})
    return rows


def summ(rows):
    out = {'games': len(rows), 'detail': rows}
    for key in ('zhu', 'zhong', 'fan'):
        sub = [r for r in rows if r['identity'] == key and r['won'] is not None]
        w = sum(1 for r in sub if r['won'])
        p, lo, hi = wilson(w, len(sub))
        out[key] = {'n': len(sub), 'won': w, 'winRate': p, 'ci': [lo, hi]}
    allv = [r for r in rows if r['won'] is not None]
    w = sum(1 for r in allv if r['won'])
    p, lo, hi = wilson(w, len(allv))
    out['all'] = {'n': len(allv), 'won': w, 'winRate': p, 'ci': [lo, hi]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker-id', type=int, default=0, dest='worker_id')
    ap.add_argument('--games', type=int, default=150000)
    ap.add_argument('--seed-start', type=int, default=0, dest='seed_start')
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--eps', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--buffer', type=int, default=50000)
    ap.add_argument('--update-every', type=int, default=5, dest='update_every')
    ap.add_argument('--target-sync', type=int, default=500, dest='target_sync')
    ap.add_argument('--log-every', type=int, default=25000, dest='log_every')
    ap.add_argument('--ckpt-at', default='25000,75000,150000', dest='ckpt_at')
    ap.add_argument('--resume', default='')
    ap.add_argument('--eval-games', type=int, default=200, dest='eval_games')
    ap.add_argument('--eval-seed-start', type=int, default=900000, dest='eval_seed_start')
    ap.add_argument('--eval-only', action='store_true', dest='eval_only')
    ap.add_argument('--weights', default='')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    args.ckpt_at = set(int(x) for x in args.ckpt_at.split(',') if x.strip())

    seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_games))
    if args.eval_only:
        rows = run_eval(args.weights or None, seeds, max_rounds=args.max_rounds)
        S = summ(rows)
        tag = os.path.basename(args.weights).replace('.pt', '') if args.weights else 'Z'
        print(f"[{tag}] all {S['all']['won']}/{S['all']['n']} = {S['all']['winRate']:.3f} | "
              f"zhu {S['zhu']['won']}/{S['zhu']['n']} zhong {S['zhong']['won']}/{S['zhong']['n']} "
              f"fan {S['fan']['won']}/{S['fan']['n']}", flush=True)
        with open(os.path.join(args.out, f'p136_eval_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump(S, f, ensure_ascii=False, indent=1)
        return

    train_worker(args)


if __name__ == '__main__':
    main()
