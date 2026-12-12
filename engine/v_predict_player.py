# -*- coding: utf-8 -*-
"""最小实验 B 组：V(s) + 一步模拟玩家。

决策链：
  A（V13）判出/不出 → 若出：
    枚举所有候选动作（每张可出牌 × 每个合法目标，can_use 过滤）
    对每个候选：deepcopy 引擎 → 执行一步 → 得 s' → V(s')（value_model）
    取 V(s') 最大的候选执行
其余（响应/濒死/弃牌）→ 规则 AI 兜底。

用法: python engine/v_predict_player.py --games 50 --side landlord
"""
import argparse
import copy
import json
import os
import sys
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class VPredictPlayer:
    """V(s)+一步模拟：A 判出后，V(s') 选动作。"""

    def __init__(self, mods, base, rng, vmodel, tok_a, vocab_a):
        self.m = mods            # {a: DeployModel A}
        self.base = base
        self.rng = rng
        self.vmodel = vmodel     # ValueNet
        self.tok_a = tok_a       # tokenizer_v13
        self.vocab_a = vocab_a
        self.n_phase = self.n_play = self.n_candidates = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _snapshot(self, game, p):
        from engine.selfplay import Recorder
        import tempfile
        rec = Recorder(0, open(os.path.join(tempfile.gettempdir(), '_vp_tmp.jsonl'),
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

    def _candidates(self, game, p):
        """枚举候选动作：(card, target) 列表（can_use 过滤）。"""
        from engine.cards import Card
        out = []
        seen = set()
        for c in list(p.hand):
            card = Card(c.name, c.suit, c.number) if hasattr(c, 'suit') else Card(c.name, 'spade', 1)
            key = (card.name, card.suit, card.number)
            if key in seen:
                continue
            seen.add(key)
            # 无目标（装备/无中）
            try:
                ok0, _ = game.can_use(p, card, [], as_card=card)
            except Exception:
                ok0 = False
            if ok0:
                out.append((card, []))
            # 单目标
            for q in game.alive_players():
                if q is p:
                    continue
                try:
                    ok, _ = game.can_use(p, card, [q], as_card=card)
                except Exception:
                    ok = False
                if ok:
                    out.append((card, [q]))
        return out

    def _V(self, snap):
        """V(s) 前向（value_model.pt）。"""
        import torch
        ids, _, _ = self.tok_a.encode_state_detailed(snap)
        if self.vocab_a['[SELF]'] not in ids:
            return None
        t = torch.tensor(ids).unsqueeze(0)
        n = len(ids)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.no_grad():
            v = self.vmodel(t.to(dev), torch.ones(1, n, dtype=torch.bool).to(dev),
                            torch.tensor([ids.index(self.vocab_a['[SELF]'])]).to(dev))
        return v.item()

    def use_phase_action(self, game, p):
        self.n_phase += 1
        rec = self._snapshot(game, p)
        d = self.m['a'].decide(rec)
        if not d['play']:
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'A_hold'})
            return False
        self.n_play += 1
        cands = self._candidates(game, p)
        if not cands:
            return self.base.use_phase_action(game, p)
        self.n_candidates += len(cands)
        # 一步模拟：each candidate → deepcopy → execute → V(s')
        best = None
        best_v = -1e9
        for card, tgts in cands:
            try:
                g2 = copy.deepcopy(game)
                p2 = next(x for x in g2.players if x.name == p.name)
                g2.strat = self.base  # 模拟用规则执行（只执行候选动作一步）
                res_ok = g2.use_phase_action(p2, card, tgts) if hasattr(g2, 'use_phase_action') else False
                if not res_ok:
                    continue
                snap2 = self._snapshot(g2, p2)
                v = self._V(snap2)
                if v is None:
                    continue
                if v > best_v:
                    best_v = v
                    best = (card, tgts)
            except Exception:
                continue
        if best is None:
            return self.base.use_phase_action(game, p)
        card, tgts = best
        try:
            return self._play_card(game, p, card, tgts)
        except Exception as e:
            return self.base.use_phase_action(game, p)

    def _play_card(self, game, p, card, tgts):
        """引擎内真正打出（use_card 是出牌入口，补记决策）。"""
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return False
        try:
            game.use_card(p, phys, tgts)
            if game.recorder is not None:
                cs = [phys.name + str(getattr(phys, 'number', ''))]
                ts = [t.name for t in tgts if t.alive]
                game.record('chooseToUse', p, 'phaseUse',
                            {'cards': cs, 'targets': ts, 'bool': True})
            return True
        except Exception:
            return self.base.use_phase_action(game, p)


def load_v_model():
    import torch
    from src.train.train_value import ValueNet
    from src.tok.tokenizer_v13 import Tokenizer
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    tok = Tokenizer(vocab)
    vm = ValueNet(len(vocab))
    vm.load_state_dict(torch.load(os.path.join(ROOT, 'data_z', 'value_model.pt'),
                                  map_location='cpu'))
    vm.eval()
    if torch.cuda.is_available():
        vm = vm.cuda()
    return vm, tok, vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--side', default='landlord', choices=['landlord', 'farmer'])
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.deploy import DeployModel
    mods = {'a': DeployModel('data_v10', use_value=False)}
    vm, tok, vocab = load_v_model()
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    cands_total = 0
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        vp = VPredictPlayer(mods, base, rng, vm, tok, vocab)
        g.strat = vp
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=60)
        except Exception as e:
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:100]}")
            continue
        wins[res['winner']] += 1
        rounds.append(res['rounds'])
        cands_total += vp.n_candidates
    n = max(1, args.games)
    print(f"===== B组 V(s)+一步模拟（{args.games}局, side={args.side}）=====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | "
          f"地主胜率 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/max(1,len(rounds)):.1f} "
          f"| 候选动作总数 {cands_total}")


if __name__ == '__main__':
    main()