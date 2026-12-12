# -*- coding: utf-8 -*-
"""
engine/fullrule_gym.py —— 自建完整规则引擎自对弈环境（core.Game + skills.py）

目的（用户 P129）：提供唯一能回答「超越教师」的实验环境——**标签来自胜负，不来自规则**。

构成：
  - 规则层：engine/core.py 的 Game（六阶段 / useCard 链 / 濒死 / 判定）
  - 技能层：engine/skills.py（31 将技能）
  - 决策层：RuleAI 接管 9 个决策接口（双方 AI，非 self-play 评估）
起局：随机武将 + 随机身份（3 人：主 / 反 / 反），随机 seed。

门禁（写死）：
  ① 单进程吞吐 ≥1 局/秒
  ② 1000 局零崩溃
  ③ 胜负分布非退化（不是全一个结果）

用法：
  .venv/Scripts/python.exe engine/fullrule_gym.py --games 1000
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.core import Game
from engine.cards import build_full_deck, build_binglin_deck
from engine.ai import RuleAI
from engine.mode_doudizhu import DoudizhuGame

HP = DoudizhuGame.HP
GENDER = DoudizhuGame.GENDER
SKILLS_OF = DoudizhuGame.SKILLS_OF


class FullRuleGame(Game):
    """core.Game 子类：实现 9 个决策接口 + 身份模式胜负判定。"""

    def __init__(self, rng=None, strat=None, deck=None):
        super().__init__(rng=rng, deck=deck if deck is not None else build_full_deck())
        self.strat = strat
        self.recorder = None
        self.winner = None
        self.stall = False

    # ---------- 9 个决策接口（委托策略） ----------
    def ask_use_phase_action(self, p):
        if self.strat is None:
            return False
        return self.strat.use_phase_action(self, p)

    def choose_to_discard(self, p, num, area='h', prompt=''):
        if self.strat is None:
            return p.getPosCards(area)[:num]
        return self.strat.choose_discard(self, p, num, area, prompt)

    def ask_wuxie(self, p, ev):
        if self.strat is None:
            return False
        return self.strat.wuxie(self, p, ev)

    def ask_save(self, savior, dying):
        if self.strat is None:
            for c in list(savior.hand):
                if c.name == 'tao':
                    savior.hand.remove(c)
                    self.discard.append(c)
                    self.recover(dying, 1)
                    return True
            return False
        return self.strat.save(self, savior, dying)

    def ask_respond(self, p, card_spec, prompt='', evt='respond'):
        if self.strat is None:
            want = card_spec.get('name') if isinstance(card_spec, dict) else None
            for c in p.hand:
                if want is None or c.name == want:
                    p.hand.remove(c)
                    self.discard.append(c)
                    p.recordRespond(c)
                    return True
            return False
        return self.strat.respond(self, p, card_spec, prompt, evt=evt)

    def choose_card_from(self, t, picker, area='hejsx', prompt='', force=False):
        if self.strat is None:
            cards = t.getPosCards(area)
            return cards[0] if cards else None
        return self.strat.choose_card_from(self, t, picker, area, prompt, force)

    def choose_one_of(self, p, cards, prompt=''):
        if self.strat is None:
            return cards[0] if cards else None
        return self.strat.choose_one_of(self, p, cards, prompt)

    def choose_effect_option(self, p, skill, options):
        if self.strat is None:
            return options[0] if options else None
        return self.strat.choose_effect_option(self, p, skill, options)

    def ask_use_sha(self, holder, target, prompt=''):
        if self.strat is None:
            return None
        try:
            return self.strat.use_sha(self, holder, target, prompt)
        except Exception:
            return None


    def choose_steal_targets(self, p, num=2):
        if self.strat is None:
            others = [q for q in self.alive_players() if q is not p]
            return others[:num]
        try:
            return self.strat.choose_steal_targets(self, p, num)
        except Exception:
            return [q for q in self.alive_players() if q is not p][:num]

    def draw_recover(self, other, n=2):
        if self.strat is None:
            for _ in range(n):
                if self.pile:
                    other.hand.append(self.pile.pop())
            return
        try:
            self.strat.draw_recover(self, other)
        except Exception:
            for _ in range(n):
                if self.pile:
                    other.hand.append(self.pile.pop())

    # ---------- 身份模式胜负 ----------
    def on_die(self, p, source):
        # 身份模式：死亡后立即结算（主死→反胜；反全灭→主胜）
        self.check_result()

    def check_result(self):
        zhu = self.zhu
        if zhu is None:
            self.over = True
            self.winner = None
            return
        fans = [p for p in self.players if p.identity == 'fan']
        zhu_alive = zhu.isAlive()
        fan_alive = any(p.isAlive() for p in fans)
        if not zhu_alive:
            self.over = True
            self.winner = 'fan'
        elif not fan_alive:
            self.over = True
            self.winner = 'zhu'


def new_game(seed, n_players=3, deck_kind='full', idents=None, zhu_hp_bonus=0):
    rng = random.Random(seed)
    deck = build_full_deck() if deck_kind == 'full' else build_binglin_deck()
    g = FullRuleGame(rng=rng, strat=RuleAI(rng=rng), deck=deck)
    pool = list(HP.keys())
    names = rng.sample(pool, n_players)
    # 身份：固定二阵营（不引入内奸独活）
    #   默认 1 主 + (n-1) 反（P130 口径，主公座位随机）
    #   传入 idents 时按给定身份表（如 4 人 1主+1忠+2反，主忠同属 zhu 方）
    if idents is None:
        idents = ['fan'] * n_players
        idents[rng.randrange(n_players)] = 'zhu'
    else:
        idents = list(idents)
        n_players = len(idents)
    zhu_seat = idents.index('zhu') if 'zhu' in idents else 0
    for i, (nm, ident) in enumerate(zip(names, idents)):
        hp = HP.get(nm, 4)
        if ident == 'zhu':
            hp += zhu_hp_bonus
        p = g.add_player(nm, i, hp, hp, ident)
        p.gender = GENDER.get(nm, 'male')
        for sid in SKILLS_OF.get(nm, []):
            p.skills.append(sid)
    g.zhu = g.players[zhu_seat]
    return g


def play_one(seed, n_players=3, max_rounds=40):
    g = new_game(seed, n_players)
    g.phaseLoop(max_rounds=max_rounds)
    if not g.over:
        g.check_result()
    return {'seed': seed, 'winner': g.winner, 'over': g.over, 'stall': g.stall,
            'rounds': g.roundNumber, 'alive': [p.name for p in g.players if p.isAlive()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=1000)
    ap.add_argument('--players', type=int, default=3)
    ap.add_argument('--seed-start', type=int, default=0, dest='seed_start')
    ap.add_argument('--max-rounds', type=int, default=40, dest='max_rounds')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    results = []
    crashes = []
    t0 = time.time()
    for i in range(args.games):
        seed = args.seed_start + i
        try:
            r = play_one(seed, args.players, args.max_rounds)
            results.append(r)
        except Exception as e:
            crashes.append({'seed': seed, 'err': f'{type(e).__name__}: {str(e)[:120]}',
                            'tb': traceback.format_exc()[-400:]})
        if (i + 1) % 100 == 0 or i == args.games - 1:
            dt = time.time() - t0
            print(f'[{i+1}/{args.games}] {(i+1)/max(dt,1e-9):.2f} 局/秒 崩溃={len(crashes)} '
                  f'stall={sum(1 for r in results if r["stall"])}', flush=True)

    dt = time.time() - t0
    dist = Counter(r['winner'] for r in results)
    n = len(results)
    stalls = sum(1 for r in results if r['stall'])
    throughput = n / max(dt, 1e-9)
    nondegen = len([v for v in dist.values() if v > 0]) >= 2
    gate = {'throughput': throughput, 'crashes': len(crashes), 'n': n, 'dist': dict(dist),
            'stalls': stalls, 'nonDegenerate': nondegen,
            'pass': throughput >= 1.0 and len(crashes) == 0 and nondegen}
    print('\n===== fullrule_gym 门禁 =====')
    print(f'① 吞吐 = {throughput:.2f} 局/秒（需 ≥1.0）')
    print(f'② 崩溃 = {len(crashes)}（需 0）')
    print(f'③ 胜负分布 = {dict(dist)}；stall={stalls}；非退化={nondegen}')
    print(f'门禁: {"通过" if gate["pass"] else "未通过"}')
    if crashes:
        print('崩溃样本:', crashes[0]['err'])
    out = {'config': {'games': args.games, 'players': args.players, 'seedStart': args.seed_start,
                      'maxRounds': args.max_rounds, 'deck': 'full',
                      'engine': 'engine/core.py Game 子类 + engine/skills.py',
                      'decisions': 'RuleAI 接管 9 接口（双方 AI）'},
           'gate': gate, 'crashes': crashes[:20], 'detail': results}
    with open(os.path.join(args.out, 'fullrule_gym_gate.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved fullrule_gym_gate.json')


if __name__ == '__main__':
    main()
