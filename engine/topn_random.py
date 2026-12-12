# -*- coding: utf-8 -*-
"""top-N 随机选：任务B 输出 top-N 候选，随机选一个执行（无 V(s)）。

用于四趋势实验（top-1 / top-3 已测，补 top-2 / top-5）：
  top-1 = 44% (监督链确定选)
  top-3 随机 = 66% (C组已测)
  待补：top-2 随机、top-5 随机

用法: python engine/topn_random.py --games 100 --topn 2
"""
import argparse
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class TopNRandPlayer:
    """任务B top-N 候选里随机选一张（不改 mask/分流，其余同监督链）。"""

    def __init__(self, mods, base, rng, topn):
        self.m = mods
        self.base = base
        self.rng = rng
        self.topn = topn
        self.n_phase = self.n_play = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _snapshot(self, game, p):
        from engine.selfplay import Recorder
        import tempfile
        rec = Recorder(0, open(os.path.join(tempfile.gettempdir(), '_tn_tmp.jsonl'),
                               'w', encoding='utf-8'))
        snap = rec._player_state(game, p)
        snap['event'] = getattr(game, 'phase', 'phaseUse') or 'phaseUse'
        snap['phase'] = 1
        snap['deck'] = len(game.pile)
        snap['round'] = game.roundNumber + 1
        snap['others'] = []
        for q in sorted(game.alive_players(), key=lambda x: x.seat):
            if q is p:
                continue
            o_used = [getattr(c, 'name', c) for h in q.history
                      for c in h.get('useCard', []) + h.get('respond', [])][-12:]
            lu = getattr(game, 'last_use', None)
            o_last = {'c': lu['c'], 't': lu.get('t', [])} if lu and lu.get('p') is q else {}
            o_resp = [getattr(c, 'name', c) for h in q.history
                      for c in h.get('respond', [])][-12:]
            snap['others'].append({
                'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                'handCount': q.countCards('h'), 'identity': q.identity,
                'dead': not q.alive,
                'equips': [e.name for e in q.equips.values()],
                'judge': [j.name for j in q.judge_area],
                'turned': False, 'linked': False, 'marks': {},
                'used': o_used, 'lastUsed': o_last, 'resp': o_resp,
            })
        return {'state': snap, 'result': {}}

    def use_phase_action(self, game, p):
        import torch
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        self.n_phase += 1
        rec = self._snapshot(game, p)
        if not self.m['a'].decide(rec)['play']:
            return False
        self.n_play += 1
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        ids, hp, _ = self.m['tb'].encode_state_detailed(rec)
        n = len(ids)
        hpt = torch.full((1, 24), -1, dtype=torch.long)
        k = min(len(hp), 24)
        hpt[0, :k] = torch.tensor(hp[:k])
        lm = torch.zeros((1, 24), dtype=torch.long)
        _legal = compute_legal_mask(game, p, hand_sorted)
        for _j in range(min(len(_legal), 24)):
            lm[0, _j] = _legal[_j]
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.no_grad():
            logits = self.m['mb'](torch.tensor(ids).unsqueeze(0).to(dev),
                                  torch.ones(1, n, dtype=torch.bool).to(dev),
                                  hpt.to(dev), lm.to(dev))
        # top-N 候选（合法位置里取）
        legal_idx = [i for i in range(min(len(hand_sorted), 24)) if lm[0, i] == 1]
        if not legal_idx:
            return self.base.use_phase_action(game, p)
        scored = sorted(legal_idx, key=lambda i: -logits[0, i].item())[:self.topn]
        chosen_idx = self.rng.choice(scored)
        chosen = hand_sorted[chosen_idx]
        card = Card(chosen.get('name'), chosen.get('suit') or 'spade',
                    chosen.get('number') or 1)
        # 分流（同监督链）
        if card.cardtype == 'equip':
            return self.base._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return self.base._use_phased(game, p, card, [p])
        tgts = []
        for q in game.alive_players():
            if q is p:
                continue
            try:
                ok, _ = game.can_use(p, card, [q], as_card=card)
            except Exception:
                ok = False
            if ok:
                tgts.append(q)
                break
        if not tgts:
            return self.base.use_phase_action(game, p)
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return self.base.use_phase_action(game, p)
        try:
            game.use_card(p, phys, [tgts[0]])
            return True
        except Exception:
            return self.base.use_phase_action(game, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--topn', type=int, default=2)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from engine.super_player import load_all

    mods = load_all()
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        tp = TopNRandPlayer(mods, base, rng, args.topn)
        g.strat = tp
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        wins[res['winner']] += 1
        rounds.append(res.get('rounds'))
    n = max(1, args.games)
    print(f"===== top-{args.topn} 随机选（{args.games}局）=====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | "
          f"地主胜率 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/max(1,len(rounds)):.1f}")


if __name__ == '__main__':
    main()