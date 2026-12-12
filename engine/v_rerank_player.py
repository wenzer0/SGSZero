# -*- coding: utf-8 -*-
"""最小实验 B' 组：V(s) 重排序玩家（用户轻量设计）。

决策链：
  1) 任务 A 判"该不该出"（不出 → pass）
  2) 任务 B 给每个候选打分，取 top-3（3 张最可能出的牌）
  3) 对 top-3 各配目标（C 或规则），deepcopy 模拟出牌 → s' → V(s') 重排取最优执行
成本：3 次 deepcopy+V(s) 前向（≈一步模拟的 1/6.6，20 候选→3 候选）
判据：重排后胜率提升 → V(s) 有用；没提升 → V(s) 质量不够
进度：每 50 局打印（防盲盒）
用法: python engine/v_rerank_player.py --games 100 --side landlord
"""
import argparse
import copy
import json
import os
import sys
import random


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from engine.shared_legal import compute_legal_mask
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class VRerankPlayer:
    def __init__(self, mods, base, rng, vmodel, tok_a, vocab_a):
        self.m = mods
        self.base = base
        self.rng = rng
        self.vmodel = vmodel
        self.tok_a = tok_a
        self.vocab_a = vocab_a
        self.n_phase = self.n_play = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _snapshot(self, game, p):
        from engine.selfplay import Recorder
        import tempfile
        rec = Recorder(0, open(os.path.join(tempfile.gettempdir(), '_vr_tmp.jsonl'),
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

    def _V(self, snap):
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

    def _top3_candidates(self, game, p):
        """任务 B 打分 → top-3 候选（卡名去重），各配合法目标。"""
        import torch
        st = self._snapshot(game, p)['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        ids, hand_pos, _ = self.m['tb'].encode_state_detailed({'state': st})
        n = len(ids)
        hp = torch.full((1, 24), -1, dtype=torch.long)
        k = min(len(hand_pos), 24)
        hp[0, :k] = torch.tensor(hand_pos[:k])
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        lm = torch.zeros((1, 24), dtype=torch.long)
        _legal = compute_legal_mask(game, p, hand_sorted)  # can_use 现算，非 None/全1
        for _j in range(min(len(_legal), 24)):
            lm[0, _j] = _legal[_j]
        with torch.no_grad():
            logits = self.m['mb'](torch.tensor(ids).unsqueeze(0).to(dev),
                                  torch.ones(1, n, dtype=torch.bool).to(dev),
                                  hp.to(dev), lm.to(dev))
        top = logits[0].argsort(descending=True).tolist()
        out = []
        seen = set()
        for idx in top:
            if idx >= len(hand_sorted):
                continue
            nm = hand_sorted[idx].get('name')
            if nm in seen:
                continue
            seen.add(nm)
            out.append(nm)
            if len(out) >= 3:
                break
        # 目标：对每个候选查合法目标（首个即可，V 重排重点在牌）
        from engine.cards import Card
        cands = []
        for nm in out:
            phys = next((c for c in p.hand if c.name == nm), None)
            if phys is None:
                continue
            card = Card(nm, phys.suit, phys.number) if hasattr(phys, 'suit') else Card(nm, 'spade', 1)
            tgts = []
            for q in game.alive_players():
                if q is p:
                    continue
                try:
                    ok, _ = game.can_use(p, card, [q], as_card=card)
                except Exception:
                    ok = False
                if ok:
                    tgts.append(q); break
            cands.append((card, tgts))
        return cands

    def use_phase_action(self, game, p):
        self.n_phase += 1
        rec = self._snapshot(game, p)
        d = self.m['a'].decide(rec)
        if not d['play']:
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'A_hold'})
            return False
        self.n_play += 1
        cands = self._top3_candidates(game, p)
        if not cands:
            return self.base.use_phase_action(game, p)
        best = cands[0]
        best_v = -1e9
        for card, tgts in cands:
            try:
                g2 = copy.deepcopy(game)
                p2 = next(x for x in g2.players if x.name == p.name)
                phys2 = next((c for c in p2.hand if c.name == card.name), None)
                if phys2 is None:
                    continue
                g2.use_card(p2, phys2, tgts)
                v = self._V(self._snapshot(g2, p2))
                if v is not None and v > best_v:
                    best_v = v
                    best = (card, tgts)
            except Exception:
                continue
        card, tgts = best
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return self.base.use_phase_action(game, p)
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


def load_all():
    import torch
    from src.deploy import DeployModel
    from src.train.model_taskb import TaskBModel
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.train_value import ValueNet
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    tok = Tokenizer(vocab)
    a_deploy = DeployModel('data_v10', use_value=False)
    vocab_b = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    mb = TaskBModel(len(vocab_b))
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location='cpu'))
    mb.eval()
    if torch.cuda.is_available():
        mb = mb.cuda()
    vmodel = ValueNet(len(vocab))
    vmodel.load_state_dict(torch.load(os.path.join(ROOT, 'data_z', 'value_model.pt'),
                                      map_location='cpu'))
    vmodel.eval()
    if torch.cuda.is_available():
        vmodel = vmodel.cuda()
    return {'a': a_deploy, 'mb': mb, 'tb': Tokenizer(vocab_b)}, vmodel, tok, vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    mods, vmodel, tok, vocab = load_all()
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        vp = VRerankPlayer(mods, base, rng, vmodel, tok, vocab)
        g.strat = vp
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=80)
        except Exception as e:
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:80]}")
            continue
        wins[res['winner']] += 1
        rounds.append(res['rounds'])
        if (i + 1) % 50 == 0:
            n = i + 1
            print(f"  进度 {n}局: 地主 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/len(rounds):.1f}",
                  flush=True)
    n = max(1, args.games)
    print(f"===== B'组 V(s)重排序（{args.games}局）=====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | "
          f"地主胜率 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/max(1,len(rounds)):.1f}")


if __name__ == '__main__':
    main()