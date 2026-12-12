# -*- coding: utf-8 -*-
"""
engine/sim_model_game.py — 模型整局实战模拟（定任务A主力模型）

目的：回答"V10 还是 V11 当主力"——用整局胜率说话，不看单点 acc。

方法（混合 AI）：
  - 出牌阶段每一步：先问任务A模型"该忍还是该冲"
      - 模型判"不出"（忍）→ 本步不出牌（保持手牌）
      - 模型判"出"（冲）  → 规则 AI 正常执行一步（出什么由规则定）
  - 其余阶段（响应/弃牌/濒死）全部规则 AI 管
  - 对照组：纯规则 AI（无模型）

注意（诚实边界）：
  - 这不是"模型完整打一局"——任务B/C 未做，选牌/选目标仍靠规则
  - 它验证的是：任务A 的"忍/冲"判断放进整局后，哪个模型让对局走向更好

用法：
  .venv/Scripts/python.exe engine/sim_model_game.py --games 100 --model data_v10
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_state(game, p):
    """引擎 Player -> deploy 可吃的 state（与 Recorder._player_state 一致的核心字段）。"""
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


class ModelGateAI:
    """混合 AI：模型把关"忍/冲"，规则 AI 执行出牌。"""

    def __init__(self, deploy, base_ai, rng):
        self.deploy = deploy
        self.base = base_ai
        self.rng = rng
        self.hold_cnt = 0
        self.push_cnt = 0

    # -- 转发规则 AI 的所有决策方法（响应/弃牌/濒死/选目标等） --
    def __getattr__(self, name):
        return getattr(self.base, name)

    def use_phase_action(self, game, p):
        """每步：先问模型忍/冲。忍→不动；冲→规则出。"""
        # 构造当前局面的 record（deploy 决策用）
        rec = {'state': build_state(game, p), 'result': {}}
        d = self.deploy.decide(rec)
        if not d['play']:
            # 模型判忍
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True, 'via': 'model_hold'})
            self.hold_cnt += 1
            return False
        self.push_cnt += 1
        return self.base.use_phase_action(game, p)


def load_deploy(data_dir, ckpt=None):
    sys.path.insert(0, ROOT)
    from src.deploy import DeployModel
    import os as _os
    if ckpt is None:
        ckpt = _os.path.join(ROOT, data_dir, 'taskA_model.pt')
    return DeployModel(data_dir, ckpt=ckpt, use_value=False)


def run_games(games, deploy=None, seed_start=0, label=''):
    import json
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    # 不打日志跑局，只统计
    wins = {'zhu': 0, 'fan': 0, None: 0}
    rounds = []
    holds = pushes = 0
    errs = 0
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        game = DoudizhuGame(rng=rng, strat=base, mode='normal')
        if deploy is not None:
            gate = ModelGateAI(deploy, base, rng)
            game.strat = gate
        game.recorder = None
        try:
            res = game.run_full_game(max_rounds=100)
            wins[res['winner']] += 1
            rounds.append(res['rounds'])
            if deploy is not None:
                holds += gate.hold_cnt
                pushes += gate.push_cnt
        except Exception as e:
            errs += 1
            if errs <= 2:
                print(f"  [err {label} sd{sd}] {type(e).__name__}: {e}")
    n = games
    return {
        'label': label, 'wins': wins, 'rounds': rounds, 'holds': holds,
        'pushes': pushes, 'errs': errs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--seed-start', type=int, default=0)
    args = ap.parse_args()

    N = args.games
    S = args.seed_start

    # 对照组：纯规则 AI
    base_r = run_games(N, None, S, label='pure_rules')
    # V10（备份模型）
    import os as _os
    ckpt10 = _os.path.join(ROOT, 'data_v10', 'taskA_model_v10_bak.pt')
    d10 = load_deploy('data_v10', ckpt=ckpt10)
    v10_r = run_games(N, d10, S, label='V10_model')
    # V11（当前 data_v10/taskA_model.pt）
    d11 = load_deploy('data_v10')
    v11_r = run_games(N, d11, S, label='V11_model')

    def fmt(r):
        n = N
        zw = r['wins']['zhu']; fw = r['wins']['fan']; none = r['wins'][None]
        avg = sum(r['rounds']) / max(1, len(r['rounds']))
        s = (f"{r['label']:<11} 地主 {100*zw/n:.0f}% 农民 {100*fw/n:.0f}% "
             f"平 {none} | 均轮 {avg:.1f} | 异常 {r['errs']}")
        if r['label'] != 'pure_rules':
            s += f" | 模型忍 {r['holds']} / 冲 {r['pushes']}"
        return s

    print(f"\n===== 整局实战模拟（{N}局/组, seed {S}-{S+N-1}）=====")
    print(fmt(base_r))
    print(fmt(v10_r))
    print(fmt(v11_r))


if __name__ == '__main__':
    main()