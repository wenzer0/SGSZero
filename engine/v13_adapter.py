# -*- coding: utf-8 -*-
"""V13 引擎适配层：V13 接入引擎当一方玩家（产 z 用）。

V13 控制（本实验聚焦）：
  - use_phase_action: V13(任务A) 判 出/不出；
      判"出" → 规则 AI 挑牌执行（选牌=常量，控制变量）
      判"不出" → 跳过
  - respond: 无懈响应走独立子模型（wuxie）；杀→闪等其余走规则
  - save: 规则（不是本实验目标）

引擎状态 → Recorder._player_state（已验证与 source_full 同构）→
          tokenizer_v13 编码 → V13 前向 → 动作 → 回引擎

用法: python engine/v13_adapter.py --games 200 --got 引擎  --side v13
"""
import argparse
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class HybridPlayer:
    """身份分发：V13 管 v13_side 阵营，规则 AI 管另一阵营（零动引擎）。

    v13_side='landlord' → 地主 V13 / 农民规则（配置A）
    v13_side='farmer'   → 农民 V13 / 地主规则（配置B，两农民都是 V13）

    z 符号按「记录者身份」给（V(s) 靠输入里 ID:zhu/ID:fan 区分自己在哪边）。
    """

    def __init__(self, deploy, wuxie_decide, base, rng, v13_side='landlord'):
        self.deploy = deploy          # V13 (DeployModel)
        self._wuxie_decide = wuxie_decide  # fn(rec)->bool 打不打无懈
        self.base = base              # 规则 AI（选牌/响应/濒死的落点）
        self.rng = rng
        self.v13_side = v13_side      # 'landlord' | 'farmer'
        self.n_phase = self.n_play = 0

    def _is_v13(self, p):
        # 该玩家属于 V13 阵营？(identity=='zhu' ↔ v13_side=='landlord')
        return (p.identity == 'zhu') == (self.v13_side == 'landlord')

    # ---- 规则 AI 兜底：其他决策一律转发 ----
    def __getattr__(self, name):
        return getattr(self.base, name)

    def _rec(self, game, p):
        """引擎状态 → Recorder 快照（与训练编码同构）。"""
        from engine.selfplay import Recorder
        from engine.verify_replay import ReplayCheck
        import tempfile as _t
        st = None
        # 用 Recorder 的 _player_state 直接产快照（已验证结构）
        rec = Recorder(0, open(os.path.join(_t.gettempdir(), '_v13_tmp.jsonl'), 'w', encoding='utf-8'))
        snap = rec._player_state(game, p)
        snap['event'] = getattr(game, 'phase', 'phaseUse') or 'phaseUse'
        snap['phase'] = 1
        snap['deck'] = len(game.pile)
        snap['round'] = game.roundNumber + 1
        snap['others'] = []
        for q in sorted(game.alive_players(), key=lambda x: x.seat):
            if q is p:
                continue
            o_used = []
            for h in q.history:
                o_used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
                o_used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
            lu = getattr(game, 'last_use', None)
            o_last = {'c': lu['c'], 't': lu.get('t', [])} if lu and lu.get('p') is q else {}
            o_resp = []
            for h in q.history:
                o_resp.extend(getattr(c, 'name', c) for c in h.get('respond', []))
            snap['others'].append({
                'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                'handCount': q.countCards('h'), 'identity': q.identity,
                'dead': not q.alive,
                'equips': [c.name for c in q.equips.values()],
                'judge': [c.name for c in q.judge_area],
                'turned': False, 'linked': False, 'marks': {},
                'used': o_used[-12:], 'lastUsed': o_last, 'resp': o_resp[-12:],
            })
        return {'state': snap, 'result': {}}

    def use_phase_action(self, game, p):
        """出牌阶段：V13 阵营用 V13 判出/不出；另一阵营规则。"""
        if not self._is_v13(p):
            return self.base.use_phase_action(game, p)
        self.n_phase += 1
        d = self.deploy.decide(self._rec(game, p))   # (play, confidence)
        if d['play']:
            self.n_play += 1
            return self.base.use_phase_action(game, p)
        if game.recorder is not None:
            game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'v13_hold'})
        return False

    def wuxie(self, game, p, ev):
        """无懈响应：V13 阵营走子模型；另一阵营规则。"""
        if not self._is_v13(p):
            return self.base.wuxie(game, p, ev) if hasattr(self.base, 'wuxie')                 else self.base.respond(game, p, {'name': 'wuxie'}, '', ev)
        card_spec = {'name': 'wuxie'}
        ok = self._wuxie_decide(self._rec(game, p))
        if ok:
            return self.base.respond(game, p, card_spec, prompt='', evt=ev)
        if game.recorder is not None:
            game.record('chooseToRespond', p, ev if ev else 'wuxie',
                        {'bool': False, 'via': 'v13_nowuxie'})
        return False

    def respond(self, game, p, card_spec, prompt='', evt='respond'):
        """响应：走规则（无懈由 wuxie() 接管；杀→闪等规则即可）。"""
        return self.base.respond(game, p, card_spec, prompt, evt)


def load_v13(deploy_ok=True):
    import json
    import torch
    from src.deploy import DeployModel
    from src.train.train_wuxie import SmallWuxieNet
    from src.tok.tokenizer_v13 import Tokenizer as TokA
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')

    deploy = DeployModel('data_v10', use_value=False) if deploy_ok else None

    vocab = json.load(open(os.path.join(ROOT, 'data_sha', 'vocab.json'), encoding='utf-8'))
    # wuxie 子模型用 data_v10 vocab（它训练时 D.load_vocab）
    import src.train.data as D
    import importlib
    importlib.reload(D)
    v10 = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    tok = Tokenizer(v10)
    wm = SmallWuxieNet(len(v10))
    wm.load_state_dict(torch.load(os.path.join(ROOT, 'data_v10', 'wuxie_model.pt'),
                                   map_location='cpu'))
    wm.eval()
    if torch.cuda.is_available():
        wm = wm.cuda()

    def wuxie_decide(rec):
        ids, _, _ = tok.encode_state_detailed(rec)
        t = torch.tensor(ids).unsqueeze(0)
        n = len(ids)
        if torch.cuda.is_available():
            t = t.cuda()
        with torch.no_grad():
            l = wm(t, torch.ones(1, n, dtype=torch.bool).cuda() if torch.cuda.is_available()
                   else torch.ones(1, n, dtype=torch.bool),
                   torch.tensor([ids.index(v10['[SELF]'])]).cuda() if torch.cuda.is_available()
                   else torch.tensor([ids.index(v10['[SELF]'])]))
        return l.softmax(-1)[0, 1].item() >= 0.5

    return deploy, wuxie_decide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--side', default='landlord', choices=['landlord', 'farmer'])
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    deploy, wuxie = load_v13()
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    v13_played = 0
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        vp = HybridPlayer(deploy, wuxie, base, rng, v13_side=args.side)
        g.strat = vp
        g.recorder = None
        res = g.run_full_game(max_rounds=100)
        wins[res['winner']] += 1
        rounds.append(res['rounds'])
        v13_played += vp.n_phase
    n = args.games
    tag = '地主V13' if args.side == 'landlord' else '农民V13'
    print(f"===== {tag} vs 另一阵营规则（{n} 局）=====")
    print(f"地主 {wins['zhu']} / 农民 {wins['fan']} / 平 {wins[None]}")
    print(f"地主胜率 {100*wins['zhu']/n:.0f}% | 均轮 {sum(rounds)/n:.1f} | V13出牌判断 {v13_played}")


if __name__ == '__main__':
    main()