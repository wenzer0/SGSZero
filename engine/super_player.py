# -*- coding: utf-8 -*-
"""监督链玩家（最小实验 A 组）：任务A+B+C 串联进引擎。

决策链（每步用各自模型 + 各自 vocab/tokenizer）：
  1) A（V13, data_v10 vocab=612）: 判出/不出
  2) B（taskb, data_v10_taskb vocab=546）: 从手牌选牌（hand_pos + legal_mask）
  3) C（taskc, data_v10_taskc vocab=542）: 从合法目标选（self_pos + legal_target）
其余（响应/濒死/弃牌）→ 规则 AI 兜底。

用法: python engine/super_player.py --games 50 --side landlord
"""
import argparse
import json
import os
import sys
import random


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from engine.shared_legal import compute_legal_mask

# 辅助牌（校准实验用）：已知 B 对这类牌过度确信，可降权
AUXILIARY = {'tao', 'wuzhong', 'shan', 'wuxie'}
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def load_all():
    import torch
    from src.deploy import DeployModel
    from src.train.model_taskb import TaskBModel
    from src.train.model_taskc import TaskCModel
    from src.tok.tokenizer_v13 import Tokenizer as TokA
    from src.tok.tokenizer_v13 import Tokenizer as TokBC  # B/C 也用 v13（有LS无MYHP，与 taskb/taskc vocab 匹配）

    a_deploy = DeployModel('data_v10', use_value=False)

    # B：data_v10_taskb
    vocab_b = json.load(open(os.path.join(ROOT, 'data_v10_taskb', 'vocab.json'), encoding='utf-8'))
    mb = TaskBModel(len(vocab_b))
    mb.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskb', 'taskb_model.pt'),
                                  map_location='cpu'))
    mb.eval()
    tb = TokBC(vocab_b)

    # C：data_v10_taskc
    vocab_c = json.load(open(os.path.join(ROOT, 'data_v10_taskc', 'vocab.json'), encoding='utf-8'))
    mc = TaskCModel(len(vocab_c))
    mc.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10_taskc', 'taskc_model.pt'),
                                  map_location='cpu'))
    mc.eval()
    tc = TokBC(vocab_c)

    if torch.cuda.is_available():
        mb = mb.cuda(); mc = mc.cuda()
    return {'a': a_deploy, 'mb': mb, 'tb': tb, 'vb': vocab_b,
            'mc': mc, 'tc': tc, 'vc': vocab_c}


class SuperPlayer:
    """监督链玩家：A+B+C 出牌，其余规则（最小实验 A 组）。"""

    def __init__(self, mods, base, rng):
        self.m = mods
        self.base = base
        self.rng = rng
        self.n_phase = self.n_play = 0
        self.n_real_play = 0  # 模型选中并真打出的次数（执行率审计）
        self.calibrate = 1.0  # 辅助牌降权系数（1.0=不校准）

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _snapshot(self, game, p):
        """引擎状态 → 与各模型训练一致的快照（A 结构，B/C 需各自 tokenizer 编码）。
        快照本身用 Recorder 全字段（同 source_full）。"""
        from engine.selfplay import Recorder
        import tempfile
        rec = Recorder(0, open(os.path.join(tempfile.gettempdir(), '_sp_tmp.jsonl'),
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
            snap['others'].append({**{k: q.__dict__.get(k) for k in
                ('hp', 'maxHp', 'handCount', 'identity')},
                'name': q.name, 'dead': not q.alive,
                'equips': [e.name for e in q.equips.values()],
                'judge': [j.name for j in q.judge_area],
                'turned': False, 'linked': False, 'marks': {},
                'used': o_used, 'lastUsed': o_last, 'resp': o_resp})
        return {'state': snap, 'result': {}}

    def use_phase_action(self, game, p):
        """A 判出 → B 选牌 → C 选目标 → 执行。"""
        self.n_phase += 1
        import torch
        rec = self._snapshot(game, p)
        d = self.m['a'].decide(rec)
        if not d['play']:
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'A_hold'})
            return False
        self.n_play += 1
        # B：从排序后手牌选牌（用 taskb tokenizer 编码同一快照）
        st = rec['state']
        hand_sorted = sorted(st['hand'],
                             key=lambda c: (c.get('number') or 0, str(c.get('suit') or ''),
                                            str(c.get('name'))))
        ids, hand_pos, _ = self.m['tb'].encode_state_detailed(rec)
        n = len(ids)
        hp = torch.full((1, 24), -1, dtype=torch.long)
        k = min(len(hand_pos), 24)
        hp[0, :k] = torch.tensor(hand_pos[:k])
        lm = torch.zeros((1, 24), dtype=torch.long)
        _legal = compute_legal_mask(game, p, hand_sorted)  # can_use 现算，非全1
        for _j in range(min(len(_legal), 24)):
            lm[0, _j] = _legal[_j]
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.no_grad():
            logits = self.m['mb'](torch.tensor(ids).unsqueeze(0).to(dev),
                                  torch.ones(1, n, dtype=torch.bool).to(dev),
                                  hp.to(dev), lm.to(dev))
            # 校准：辅助牌降权（诊断实验，默认 1.0 不启用）
            if self.calibrate != 1.0:
                for _i in range(min(len(hand_sorted), 24)):
                    if hand_sorted[_i].get('name') in AUXILIARY:
                        logits[0, _i] *= self.calibrate
            p1 = logits.argmax(-1).item()
        if p1 >= len(hand_sorted):
            return self.base.use_phase_action(game, p)
        chosen = hand_sorted[p1]
        card = game_make_card(chosen)
        # 分流：按牌型硬规则（与规则 AI 一致，不用 can_use 探测——can_use 空目标宽松会误判杀）
        if card.cardtype == 'equip':
            self.n_real_play += 1
            return self.base._use_phased(game, p, card, [])            # 装备：空目标直接装
        if card.name in ('tao', 'wuzhong', 'jiu'):
            self.n_real_play += 1
            return self.base._use_phased(game, p, card, [p])           # 桃/无中/酒：目标=自己
        # 其余（杀/锦囊）：必须走 C 选对手目标
        # C：合法目标 → C 模型选
        targets_before = target_candidates(game, p, card)
        if len(targets_before) == 0:
            return self.base.use_phase_action(game, p)
        # 用 C 选目标（legal_target=1 全给候选）
        ids_c, _, _ = self.m['tc'].encode_state_detailed(rec)
        nc = len(ids_c)
        lt = torch.zeros((1, 2), dtype=torch.long)
        for i, t in enumerate(targets_before[:2]):
            lt[0, i] = 1
        with torch.no_grad():
            logits_c = self.m['mc'](torch.tensor(ids_c).unsqueeze(0).to(dev),
                                    torch.ones(1, nc, dtype=torch.bool).to(dev),
                                    torch.tensor([ids_c.index(self.m['vc']['[SELF]'])]).to(dev),
                                    lt.to(dev))
            pc = logits_c.argmax(-1).item()
        tgt = targets_before[pc] if pc < len(targets_before) else targets_before[0]
        self.n_real_play += 1
        return self.base._use_phased(game, p, card, [tgt])


def game_make_card(chosen):
    from engine.cards import Card
    return Card(chosen.get('name'), chosen.get('suit') or 'spade',
                chosen.get('number') or 1)


def target_candidates(game, p, card):
    """合法目标（can_use 对每个存活其他玩家判）。"""
    out = []
    for q in game.alive_players():
        if q is p:
            continue
        try:
            ok, _ = game.can_use(p, card, [q], as_card=card)
        except Exception:
            ok = False
        if ok:
            out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=50)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--side', default='landlord', choices=['landlord', 'farmer'])
    ap.add_argument('--calibrate', type=float, default=1.0,
                    help='辅助牌降权系数（0.8=降20%，诊断用；1.0=关闭）')
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    mods = load_all()
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        sp = SuperPlayer(mods, base, rng)
        sp.calibrate = args.calibrate
        g.strat = sp
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:100]}")
            continue
        wins[res['winner']] += 1
        rounds.append(res['rounds'])
    n = max(1, args.games)
    print(f"===== 监督链玩家（{args.games}局, side={args.side}）=====")
    print(f"地主 {wins['zhu']} 农民 {wins['fan']} 平 {wins[None]} | "
          f"地主胜率 {100*wins['zhu']/n:.0f}% 均轮 {sum(rounds)/max(1,len(rounds)):.1f}")


if __name__ == '__main__':
    main()