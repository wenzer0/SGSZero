# -*- coding: utf-8 -*-
"""
engine/selfplay.py — 规则 AI 批量自对弈产数据（训练用）

输出与 bot/dataset.jsonl 同 schema 的 jsonl 到 engine/output/（不写 bot/！）。

每条记录 = 一个决策点：
  {"gid", "kind", "isSelf", "state": {...}, "result": {...}}
kind 覆盖：chooseToUse / chooseToRespond / chooseToDiscard / chooseControl。

用法：
  .venv/Scripts/python.exe engine/selfplay.py --games 100 --seed-start 0 --out engine/output [--tag selfplay]

注意（铁律）：训练期间只写代码；批量产数据请等主线训练结束再跑大数量。
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SUIT_LETTER = {'spade': 's', 'club': 'c', 'heart': 'h', 'diamond': 'd', 'none': 'n'}


def card_str(c):
    return f'{c.name}{c.number}{SUIT_LETTER.get(c.suit, "n")}'


def card_info(c):
    return {'name': c.name, 'number': c.number, 'suit': c.suit}


def value_of(c):
    """模拟 记录字段说明.md 中 get.value / get.useful 的 0-10 量级评分。"""
    if c.name in ('shan', 'tao', 'wuxie'):
        return 8
    if c.name in ('sha', 'wuzhong', 'juedou', 'nanman', 'wanjian', 'guohe', 'shunshou'):
        return 7
    if c.name == 'wugu':
        return 6
    if c.cardtype == 'equip':
        return 6
    if c.name == 'taoyuan':
        return 5
    if c.cardtype == 'delay':
        return 4
    return 3


class Recorder:
    """挂在 game.recorder 上；每次决策写一行 jsonl，phase 全局递增。"""

    def __init__(self, gid, fh, out_dir=None):
        self.gid = gid
        self.fh = fh
        self.phase = 0
        self.count = 0

    def _player_state(self, game, p):
        used = []
        for h in p.history:
            used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
            used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
        used = used[-24:]
        last = None
        lu = getattr(game, 'last_use', None)
        if lu and lu.get('p') is p:
            last = {'c': lu.get('c'), 't': lu.get('t', [])}
        hand = []
        for c in p.hand:
            info = card_info(c)
            info['type'] = c.cardtype
            info['v'] = value_of(c)
            info['u'] = value_of(c)
            hand.append(info)
        return {
            'gid': self.gid,
            'seat': p.seat,
            'name': p.name,
            'hp': p.hp,
            'maxHp': p.maxHp,
            'identity': p.identity,
            'hand': hand,
            'equips': [card_info(c) for c in p.equips.values()],
            'judge': [c.name for c in p.judge_area],
            'skills': list(p.skills),
            'used': used,
            'lastUsed': last or {},
            # V6清单对齐 bot.js：横置/翻面/明置标记（公开可见；引擎无铁索牌→linked恒False）
            'turned': bool(getattr(p, 'turned_over', False)),
            'linked': False,
            'marks': {k: v for k, v in dict(getattr(p, 'marks', {})).items() if isinstance(v, int) and v > 0},
            'round': game.roundNumber + 1,
            'phase': self.phase,
            'event': '',
            'deck': len(game.pile),
            'others': [],
        }

    def __call__(self, game, player, kind, event, result):
        self.phase += 1
        st = self._player_state(game, player)
        st['event'] = event
        for q in sorted(game.alive_players(), key=lambda x: x.seat):
            if q is player:
                continue
            o_used = []
            for h in q.history:
                o_used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
                o_used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
            o_used = o_used[-24:]
            lu = getattr(game, 'last_use', None)
            o_last = {}
            if lu and lu.get('p') is q:
                o_last = {'c': lu.get('c'), 't': lu.get('t', [])}
            st['others'].append({
                'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                'handCount': q.countCards('h'), 'identity': q.identity,
                'dead': not q.alive,
                'equips': [c.name for c in q.equips.values()],
                'judge': [c.name for c in q.judge_area],
                'used': o_used, 'lastUsed': o_last,
                'resp': [],
                'turned': bool(getattr(q, 'turned_over', False)),
                'linked': False,
                'marks': {k: v for k, v in dict(getattr(q, 'marks', {})).items() if isinstance(v, int) and v > 0},
            })
        rec = {
            'gid': self.gid,
            'kind': kind,
            'isSelf': False,
            'state': st,
            'result': result,
        }
        self.fh.write(json.dumps(rec, ensure_ascii=False, separators=(',', ':')) + '\n')
        self.count += 1


def run_games(games, seed_start, out_path, max_rounds=200, mode='binglin'):
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    t0 = time.time()
    records = 0
    with open(out_path, 'w', encoding='utf-8') as fh:
        for i in range(games):
            seed = seed_start + i
            rng = random.Random(seed)
            game = DoudizhuGame(rng=rng, strat=RuleAI(rng=rng), mode=mode)
            game.recorder = Recorder(i, fh)
            res = game.run_full_game(max_rounds=max_rounds)
            wins[res['winner']] += 1
            rounds.append(res['rounds'])
            records += game.recorder.count
    dt = time.time() - t0
    return wins, rounds, records, dt


def main():
    ap = argparse.ArgumentParser(description='规则AI批量自对弈产数据')
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    ap.add_argument('--tag', default='selfplay')
    ap.add_argument('--max-rounds', type=int, default=200)
    ap.add_argument('--mode', default='binglin', choices=['binglin', 'normal'],
                    help='binglin=兵临城下(默认) | normal=休闲/正式服')
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f'{args.tag}_n{args.games}_s{args.seed_start}.jsonl')

    wins, rounds, records, dt = run_games(args.games, args.seed_start, out_path,
                                          max_rounds=args.max_rounds, mode=args.mode)
    n = args.games
    print(f'===== selfplay {n} 局 =====')
    print(f'地主胜: {wins["zhu"]} ({100*wins["zhu"]/n:.0f}%)  '
          f'农民胜: {wins["fan"]} ({100*wins["fan"]/n:.0f}%)  '
          f'平/超时: {wins[None]}')
    if rounds:
        print(f'平均轮数: {sum(rounds)/n:.1f}  最大: {max(rounds)}')
    print(f'决策记录条数: {records}  耗时: {dt:.1f}s ({records/max(dt,1e-9):.0f} 条/s)')
    print(f'输出: {out_path}')


if __name__ == '__main__':
    main()