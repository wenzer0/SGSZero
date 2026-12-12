# -*- coding: utf-8 -*-
"""
engine/p135_dqn_fair.py —— 公平底座上的 DQN 重训（2 进程 × 15 万 = 30 万局）

底座（P134 配置）：4 人 **1主 + 2忠 + 1反**，主公初血 4→6，双方可接管，标签来自胜负。
DQN 完全复用 P130（Q(s,a) + target + replay 50k + 末位 PASS、状态与动作表示不变），只换环境配置。

关键修正：**身份位置随机打乱**（P134 里 seat0 恒为主公；本档 shuffle 后 seat0 可为 zhu/zhong/fan），
          评估才能按身份分层。

规模：2 进程 × 150,000 = 300,000 局；ckpt 25k/75k/150k（每进程）→ 全局 5万/15万/30万。
w=0 门禁：**固定 seed 的未训练 QNet 快照**（torch.manual_seed(1234)），同批 seed 比零权重，动作真变才往下。
评估：训练策略接管 seat0 vs 规则 AI 其余，seed 900000..900199（200 局），逐 ckpt 单独落盘，**按阵营 + 身份分层**。

判据（写死）：
  达标：某 ckpt 对规则基线 0.525 的配对胜率 >0.525 且配对 CI 下界 >0.525 → 检出超越
  止损：所有 ckpt ≈0.525、配对不显著、门禁过 → 未检出方向

用法：
  .venv/Scripts/python.exe engine/p135_dqn_fair.py --worker-id 0 --games 150000 --seed-start 0
  .venv/Scripts/python.exe engine/p135_dqn_fair.py --eval-only --weights <ckpt>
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import QNet, DQNPolicy, state_of, card_onehot, reward_of

IDENT_BASE = ['zhu', 'zhong', 'zhong', 'fan']
HP_BONUS = 2
RULE_BASELINE = 0.525   # P134 组合臂规则 AI fan 胜率


def shuffled_idents(seed):
    """身份位置随机打乱（配比不变），使 seat0 可为 zhu/zhong/fan。"""
    rng = random.Random(seed ^ 0x9E3779B9)
    arr = list(IDENT_BASE)
    rng.shuffle(arr)
    return arr


def make_game(seed, max_rounds=40):
    idents = shuffled_idents(seed)
    g = new_game(seed, len(idents), deck_kind='full', idents=idents, zhu_hp_bonus=HP_BONUS)
    g.strat = RuleAI(rng=random.Random(seed))
    return g


def train_worker(args):
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234 + args.worker_id); np.random.seed(1234 + args.worker_id)
    random.seed(1234 + args.worker_id)

    net = QNet()
    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location='cpu'))
        print(f'[w{args.worker_id}] resumed from {args.resume}', flush=True)
    target = QNet(); target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    buf = deque(maxlen=args.buffer)
    policy = DQNPolicy(rng=random.Random(args.worker_id), net=net, target=target,
                       target_seats={0, 1, 2, 3}, explore=True, eps=args.eps, buffer=buf)
    policy.replay['on'] = True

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
        if last and last.get('s') is not None:
            R = reward_of(winner, last.get('identity'))
            buf.append({'s': last['s'], 'acts': last['acts'], 'idx': last['idx'], 'R': R})
            rec['R'] = R
        if len(buf) >= args.batch and (i + 1) % args.update_every == 0:
            idxs = np.random.choice(len(buf), size=min(args.batch, len(buf)), replace=False)
            loss_sum = 0.0
            for j in idxs:
                tr = buf[j]
                s = torch.tensor(tr['s'], dtype=torch.float32)
                q = net(s, torch.tensor(tr['acts']))[tr['idx']]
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
            pth = os.path.join(args.out, f'p135_w{args.worker_id}_ckpt{i+1}.pt')
            torch.save(net.state_dict(), pth)
            print(f'[w{args.worker_id}] ckpt {pth}', flush=True)

    pth = os.path.join(args.out, f'p135_w{args.worker_id}_final.pt')
    torch.save(net.state_dict(), pth)
    out = {'worker': args.worker_id, 'games': len(games),
           'config': {k: (sorted(v) if isinstance(v, set) else v) for k, v in vars(args).items()},
           'dist': dict(Counter(g['winner'] for g in games)), 'detail': games}
    with open(os.path.join(args.out, f'p135_w{args.worker_id}.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'[w{args.worker_id}] done {len(games)} 局 dist={dict(Counter(g["winner"] for g in games))}', flush=True)


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def paired_wald(b, c, n, z=1.96):
    if n <= 0:
        return 0.0, [0.0, 0.0], 1.0
    diff = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) - (b - c) ** 2 / n)) / n
    m = b + c
    p = 1.0 if m == 0 else min(1.0, sum(comb(m, i) for i in range(0, min(b, c) + 1)) * 2 / (2 ** m))
    return diff, [diff - z * se, diff + z * se], p


def run_eval(weights, seeds, players=4, max_rounds=40):
    """seat0 = 训练策略；其余座位规则 AI；按 seat0 身份分层"""
    if weights is None:
        torch.manual_seed(1234)
        net = QNet()
    else:
        net = QNet()
        net.load_state_dict(torch.load(weights, map_location='cpu'))
    pol = DQNPolicy(rng=random.Random(1234), net=net, target=None,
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


def pair(rowsA, rowsB):
    a = {r['seed']: r for r in rowsA}
    b = {r['seed']: r for r in rowsB}
    res = {}
    for layer in ('all', 'fan', 'zhong', 'zhu'):
        bb = cc = n = 0
        for s in a:
            if s not in b:
                continue
            ra, rb = a[s], b[s]
            if layer != 'all' and ra['identity'] != layer:
                continue
            if ra['won'] is None or rb['won'] is None:
                continue
            n += 1
            if ra['won'] and not rb['won']:
                bb += 1
            elif rb['won'] and not ra['won']:
                cc += 1
        d, ci, p = paired_wald(bb, cc, n)
        res[layer] = {'n': n, 'aOnlyWin': bb, 'bOnlyWin': cc, 'diff': d, 'ci': ci, 'mcnemarP': p}
    return res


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
        with open(os.path.join(args.out, f'p135_eval_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump(S, f, ensure_ascii=False, indent=1)
        return

    train_worker(args)


if __name__ == '__main__':
    main()
