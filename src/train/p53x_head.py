# -*- coding: utf-8 -*-
"""P53x-2：学生目标头在评估点的实际 logits —— 为何 A≈B。
测：j 分布、三 logits 的极差、与 tgs0 一致率、训练集上同量对照。"""
import os, sys, random, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from full_dqn import act_choices, _lt
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p53b_distill import build_train, train_student, Net624, full_mask
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

ts = 20261127
X, Y_t, Y_c = build_train(20261127, n=1500)
print(f"训练样本 {len(X)}")
net_t = train_student(X, Y_t, ts, steps=2000)
net_c = train_student(X, Y_c, ts, steps=2000)

def probe(net, tag, n_game=150):
    """在真实对局评估点抽目标位 logits"""
    bc = make_bc451(20261127)
    jd = collections.Counter(); rng_list = []; match_tgs0 = 0; tot = 0
    same_logit = 0
    for gi in range(n_game):
        rng = random.Random(20261127*1000+gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            nonlocal match_tgs0, tot, same_logit
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            a, pick, q = full_mask(game, p, bc, cards)
            if a is None: return og(game,p)
            if pick.name not in ('sha','juedou','guohe','shunshou'): return og(game,p)
            tgs = _lt(game,p,pick)
            if len(tgs) < 2: return og(game,p)
            Xa = encode624(game,p,cards,pick)
            with torch.no_grad():
                qa = net(torch.from_numpy(Xa).unsqueeze(0))[0]
            tri = qa[12+3*a:15+3*a].numpy()
            j = int(np.argmax(tri)); jd[j] += 1; tot += 1
            rng_list.append(float(tri.max()-tri.min()))
            if j == 0: match_tgs0 += 1
            if float(tri.max()-tri.min()) < 1e-6: same_logit += 1
            return og(game,p)
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
    r = np.array(rng_list)
    print(f"\n[{tag}] 评估点 N={tot}")
    print(f"  j 分布: " + " ".join(f"位{k}={jd.get(k,0)}({100*jd.get(k,0)/max(1,tot):.1f}%)" for k in range(3)))
    print(f"  与 tgs[0] 一致率 (=j==0) = {100*match_tgs0/max(1,tot):.1f}%")
    print(f"  三 logits 极差: 均值={r.mean():.4f} 中位={np.median(r):.4f} p90={np.percentile(r,90):.4f}")
    print(f"  极差<1e-6（三值完全相同，argmax 必取位0）的占比 = {100*same_logit/max(1,tot):.1f}%")
    return jd, r

print("="*70)
probe(net_t, "目标学生 net_t")
probe(net_c, "对照学生 net_c")

# 训练集上学生头是否真的学会了（对照）
print("\n=== 训练集本身的目标位拟合（区分「没学会」vs「推理路径没接上」）===")
with torch.no_grad():
    q = net_t(torch.from_numpy(X[:2000]))
pred = q[:, 12:45].numpy()
truth = Y_t[:2000, 12:45]
# 对每个样本，找 truth 非零槽
ok = 0; nn_ = 0
for i in range(len(pred)):
    nz = np.nonzero(truth[i] > 0.5)[0]
    if len(nz) != 1: continue
    slot = nz[0] // 3; j_true = nz[0] % 3
    tri = pred[i, slot*3:slot*3+3]
    if int(np.argmax(tri)) == j_true: ok += 1
    nn_ += 1
print(f"  训练集目标位 j 复现准确率 = {100*ok/max(1,nn_):.1f}% (N={nn_})  多数类={100*max(np.mean([Y_t[i,12:45][np.nonzero(Y_t[i,12:45]>0.5)[0][0]%3] for i in range(len(Y_t)) if len(np.nonzero(Y_t[i,12:45]>0.5)[0])==1]), 1-np.mean([Y_t[i,12:45][np.nonzero(Y_t[i,12:45]>0.5)[0][0]%3] for i in range(len(Y_t)) if len(np.nonzero(Y_t[i,12:45]>0.5)[0])==1])):.1f}%")
