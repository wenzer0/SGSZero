# -*- coding: utf-8 -*-
"""整局模拟：出杀子专家接入 vs 全AI（对照组）。

对比口径（同一批种子）:
  对照组: 出杀场景走原 deploy.decide（任务A/V13）
  实验组: 出杀场景（手牌有杀+phaseUse）→ 子专家 P(出杀)>=0.59 判出/留，其他照旧
输出: 两组胜率/均轮 → 胜率说话，判断子专家"效果好不好"
"""
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def build_state(game, p):
    hand = []
    for c in p.hand:
        hand.append({'name': c.name, 'number': c.number, 'suit': c.suit})
    others = []
    for q in sorted(game.alive_players(), key=lambda x: x.seat):
        if q is p:
            continue
        others.append({
            'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
            'handCount': q.countCards('h'), 'identity': q.identity,
            'dead': not q.alive,
            'equips': [c.name for c in q.equips.values()],
            'judge': [c.name for c in q.judge_area],
            'turned': bool(getattr(q, 'turned_over', False)),
            'linked': getattr(q, 'linked', False),
            'marks': {k: v for k, v in dict(getattr(q, 'marks', {})).items() if isinstance(v, int) and v > 0},
        })
    return {
        'name': p.name, 'hp': p.hp, 'maxHp': p.maxHp, 'identity': p.identity,
        'hand': hand,
        'equips': [{'name': c.name, 'number': c.number, 'suit': c.suit} for c in p.equips.values()],
        'judge': [c.name for c in p.judge_area],
        'skills': list(p.skills),
        'turned': bool(getattr(p, 'turned_over', False)),
        'linked': getattr(p, 'linked', False),
        'marks': {k: v for k, v in dict(getattr(p, 'marks', {})).items() if isinstance(v, int) and v > 0},
        'round': game.roundNumber + 1,
        'phase': 'phaseUse',
        'event': 'phaseUse',
        'deck': len(game.pile),
        'others': others,
    }


class ShaGateAI:
    """出杀场景走子专家（τ=0.59），其他照旧 deploy。"""

    def __init__(self, deploy, sha_decide, base_ai, rng, tau=0.59):
        self.deploy = deploy
        self.sha = sha_decide  # fn(rec) -> bool (出杀?)
        self.base = base_ai
        self.rng = rng
        self.tau = tau
        self.sha_phases = 0    # 出杀场景触发次数
        self.sha_play = 0      # 子专家判出次数

    def __getattr__(self, name):
        return getattr(self.base, name)

    def use_phase_action(self, game, p):
        hand_names = [c.name for c in p.hand]
        if 'sha' in hand_names:
            self.sha_phases += 1
            rec = {'state': build_state(game, p), 'result': {}}
            if self.sha(rec):
                self.sha_play += 1
                return self.base.use_phase_action(game, p)
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'sha_hold'})
            return False
        d = self.deploy.decide(rec if False else {'state': build_state(game, p), 'result': {}})
        if 'play' in d and d['play']:
            return self.base.use_phase_action(game, p)
        if game.recorder is not None:
            game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'hold'})
        return False


def load_sha_decider(tau=0.59):
    """加载子专家，返回 rec -> P(出杀)>=tau。"""
    import json
    import torch
    import sys as _sys
    from src.train.train_wuxie import SmallWuxieNet
    from src.tok.tokenizer import Tokenizer

    vocab = json.load(open(os.path.join(ROOT, 'data_sha', 'vocab.json'), encoding='utf-8'))
    tok = Tokenizer(vocab)
    model = SmallWuxieNet(len(vocab))
    model.load_state_dict(torch.load(os.path.join(ROOT, 'data_sha', 'sha_model.pt'),
                                     map_location=('cuda' if torch.cuda.is_available() else 'cpu')))
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    def decide(rec):
        ids, _, _ = tok.encode_state_detailed(rec)
        t = torch.tensor(ids).unsqueeze(0)
        n = len(ids)
        mask = torch.ones(1, n, dtype=torch.bool)
        sp = torch.tensor([ids.index(vocab['[SELF]'])]).unsqueeze(0)
        if torch.cuda.is_available():
            t, mask, sp = t.cuda(), mask.cuda(), sp.cuda()
        with torch.no_grad():
            logits = model(t, mask, sp)
        p = logits.softmax(-1)[0, 1].item()
        return p >= tau

    return decide


def load_deploy():
    import sys as _sys
    _sys.path.insert(0, ROOT)
    from src.deploy import DeployModel
    return DeployModel('data_v10', use_value=False)


def run_games(games, seeds, sha_decider=None, label=''):
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    errs = 0
    for i in range(games):
        seed = seeds[i]
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        game = DoudizhuGame(rng=rng, strat=base, mode='normal')
        if sha_decider is not None:
            gate = ShaGateAI(load_deploy(), sha_decider, base, rng)
            game.strat = gate
        else:
            gate = None
        game.recorder = None
        try:
            res = game.run_full_game(max_rounds=100)
            wins[res['winner']] += 1
            rounds.append(res['rounds'])
        except Exception as e:
            errs += 1
            if errs <= 3:
                print(f"  [err {label} seed{seed}] {type(e).__name__}: {str(e)[:80]}")
    n = games
    zw = wins['zhu']; fw = wins['fan']
    avg = sum(rounds) / max(1, len(rounds))
    s = f"{label:<16} 地主 {100*zw/n:.0f}% 农民 {100*fw/n:.0f}% | 均轮 {avg:.1f} | 异常 {errs}"
    if sha_decider is not None and gate is not None:
        s += f" | 出杀场景触发 {gate.sha_phases} 判出 {gate.sha_play} ({100*gate.sha_play/max(1,gate.sha_phases):.0f}%)"
    print(s)
    return wins


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.games))

    print(f"===== 整局模拟（{args.games}局/组, 同种子）=====")
    run_games(args.games, seeds, None, label='对照组(全AI)')
    sha = load_sha_decider(tau=0.59)
    run_games(args.games, seeds, sha, label='实验组(+出杀专家)')


if __name__ == '__main__':
    main()