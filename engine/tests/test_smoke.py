# -*- coding: utf-8 -*-
"""
engine/tests/test_smoke.py — 端到端冒烟测试：跑 N 局全 AI 对局，验证结算链不崩。

运行：.venv/Scripts/python.exe engine/tests/test_smoke.py
"""
import sys, os, random, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI


def run_one(seed, max_rounds=60):
    rng = random.Random(seed)
    g = DoudizhuGame(rng=rng, strat=RuleAI(rng=rng))
    return g.run_full_game()


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    wins = {'zhu': 0, 'fan': 0, None: 0}
    errs = []
    rounds = []
    for seed in range(N):
        try:
            res = run_one(seed)
            wins[res['winner']] += 1
            rounds.append(res['rounds'])
        except Exception:
            errs.append((seed, traceback.format_exc()))
    print(f'===== 跑 {N} 局 =====')
    print(f'地主胜: {wins["zhu"]}  农民胜: {wins["fan"]}  平/超时: {wins[None]}')
    if rounds:
        print(f'平均轮数: {sum(rounds)/len(rounds):.1f}  最大: {max(rounds)}')
    if errs:
        print(f'\n!! {len(errs)} 局异常:')
        for seed, tb in errs[:3]:
            print(f'--- seed {seed} ---')
            print(tb[-1200:])
    else:
        print('OK - no errors')


if __name__ == '__main__':
    main()