# -*- coding: utf-8 -*-
"""P120 旁证：同 init 快照 vs A vs B，在 120 eval seed 上比对 seat0 argmax 决策。"""
import os, sys, random, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.mode_doudizhu import DoudizhuGame
from engine.p118_douzero_repro import Actor
from engine.p120_shaping import ShapedPolicy

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

def decisions(actor, seeds):
    """返回 {seed: [argmax chosen idx per seat0 decision]}"""
    res = {}
    for seed in seeds:
        rng = random.Random(seed)
        tr = []
        pol = ShapedPolicy(rng=rng, actor=actor, critic=None, use_shaping=False,
                           trace=tr, explore=False, temp=0.0)
        game = DoudizhuGame(rng=rng, strat=pol, mode='normal')
        game.run_full_game(max_rounds=200)
        res[seed] = [t['chosen'] for t in tr]
    return res

def main():
    seeds = list(range(950000, 950120))
    torch.manual_seed(1234); np.random.seed(1234); random.seed(1234)
    init = Actor()  # 同 init 快照，未训练
    A = Actor(); A.load_state_dict(torch.load(os.path.join(OUT,'p120_actor_A.pt'), map_location='cpu'))
    B = Actor(); B.load_state_dict(torch.load(os.path.join(OUT,'p120_actor_B.pt'), map_location='cpu'))
    di = decisions(init, seeds); da = decisions(A, seeds); db = decisions(B, seeds)

    def cmp(d1, d2):
        per_game_diff = 0; tot = 0; diff_games = 0
        for s in seeds:
            x, y = d1[s], d2[s]
            n = min(len(x), len(y))
            dd = sum(1 for i in range(n) if x[i] != y[i])
            per_game_diff += dd; tot += n
            if dd > 0: diff_games += 1
        return {'decisions_diff': per_game_diff, 'decisions_total': tot,
                'diff_rate': round(per_game_diff/max(1,tot),4), 'games_with_diff': diff_games}
    out = {
      'init_vs_A': cmp(di, da),
      'init_vs_B': cmp(di, db),
      'A_vs_B': cmp(da, db),
      'n_games': len(seeds),
      'note': 'argmax chosen idx per seat0 decision; same 120 seeds; explore=False temp=0; mode=normal'
    }
    path = os.path.join(OUT,'p120b_decision_audit.json')
    with open(path,'w',encoding='utf-8') as f: json.dump(out,f,ensure_ascii=False,indent=1)
    print(json.dumps(out,ensure_ascii=False,indent=1)); print('saved',path)

if __name__=='__main__': main()
