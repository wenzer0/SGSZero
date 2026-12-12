# -*- coding: utf-8 -*-
"""P54x-4：反事实置零到底该置哪一段？
encode624 的 165 维目标位里，槽1-10 也填了同一批敌人（_lt 对所有单目标牌给出同一合法集）
→ 只置零槽0 不删除信息。测三种置零：槽0 / 全部 165 / 全 165+451。
"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student, full_mask, TRAIN_SEEDS
from p51_ab import encode624
from full_dqn import act_choices, _lt
from p50_ab import legal_sel_v2
from p21_common import seq_encode
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

# 先量化：槽1-10 里有多少个槽也填了目标位特征（合法标记=1）
X, Yc, J = build_train(20261127, n=800)
nz_slots = []
for i in range(len(X)):
    s = X[i, 459:624].reshape(11, 15)
    legal = (s[:, 0] > 0.5).sum()
    nz_slots.append(int(legal))
c = collections.Counter(nz_slots)
print("=== encode624 里「合法标记=1」的槽数分布 ===")
for k in sorted(c):
    print(f"  {k} 个槽有目标特征: {c[k]} 次 ({100*c[k]/len(X):.1f}%)")
print(f"  平均 {np.mean(nz_slots):.2f} 个槽填了目标位 → 置零槽0 只删除 1/{np.mean(nz_slots):.1f} 的信息")

Xb, Yb, Jb = build_train(20261127, n=3000)
net, jacc, jrec, jout = train_student(Xb, Yb, Jb, 20261127, steps=3000)
print(f"\n训练 net: j_acc={100*jacc:.1f}% 位1输出={100*jout:.1f}%")

def probe(net, zero_slice, tag, n_games=120):
    bc = make_bc451(20261127)
    jd = collections.Counter(); tot = 0; wins = []
    for gi in range(n_games):
        rng = random.Random(20261127*1000+gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            nonlocal tot
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            a, pick = full_mask(game, p, bc, cards)
            if a is None: return False
            tgs = _lt(game,p,pick)
            if pick.name in ('sha','juedou','guohe','shunshou') and len(tgs) >= 2:
                XX = encode624(game,p,cards,pick).copy()
                if zero_slice is not None:
                    XX[zero_slice] = 0.0
                with torch.no_grad():
                    qa = net(torch.from_numpy(XX).unsqueeze(0))[0]
                j = int(torch.argmax(qa[12:15]).item())
                jd[j] += 1; tot += 1
                sel = [tgs[0]] if j==0 else ([tgs[1]] if j==1 else [p])
            else:
                q2 = None
                bits = (1.0,1.0,0.0)
                sel,_ = legal_sel_v2(game,p,pick,bits)
            if not sel: return False
            game.use_card(p,pick,sel,as_card=pick); return True
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner=='zhu'))
    print(f"  [{tag}] N={tot} j分布 位0={100*jd.get(0,0)/max(1,tot):.1f}% 位1={100*jd.get(1,0)/max(1,tot):.1f}% "
          f"位2={100*jd.get(2,0)/max(1,tot):.1f}%  胜率={100*sum(wins)/len(wins):.1f}%")

print("\n=== 三种置零的 j 分布与胜率 ===")
probe(net, None,            "不置零（A）")
probe(net, slice(459,474),  "只置零槽0（交付的 Az）")
probe(net, slice(459,624),  "置零全部 165 维目标位")
probe(net, slice(451,624),  "置零 451+全局8+全目标位之外的全部新增")
