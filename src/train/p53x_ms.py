# -*- coding: utf-8 -*-
"""P53x-8：槽位修正后的规范多训练种子实验。
槽位修正：训练标签写 12:15（槽0）；推理读 12:15（槽0）。
A/B 用【同一个 net】，只差目标选择逻辑 → A-B 纯净反映目标头作用。
3 训练种子（显式 torch.manual_seed）× 2 评估种子 × 3 臂。
"""
import os, sys, random, json, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from math import comb
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p50_ab import legal_sel_v2
from p53b_distill import full_mask
from p51_ab import encode624
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

def build(seedbase, n_games):
    Xs, Ys = [], []
    for i in range(n_games):
        rr = random.Random(seedbase*1000+i); base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            pr = prior_decide(game,p)
            if pr is None: return og(game,p)
            ci = pr[0]
            if ci == 11 or ci >= len(cards): return og(game,p)
            pick = cards[ci]; tgs = _lt(game,p,pick)
            if len(tgs)==0: return og(game,p)
            X = encode624(game,p,cards,pick)
            y = np.zeros(3)
            en=[q for q in game.alive_players() if q.identity!='zhu']
            tag={id(q) for q in tgs}; eo=[q for q in en if id(q) in tag]
            hl = min(eo, key=lambda q:(q.hp,q.seat)) if eo else None
            if hl is None or id(hl)==id(tgs[0]): y[0]=1.0
            elif len(tgs)>=2 and id(hl)==id(tgs[1]): y[1]=1.0
            else: y[2]=1.0
            t45 = np.zeros(45); t45[ci]=1.0
            t45[12:15] = y
            Xs.append(X); Ys.append(t45)
            return og(game,p)
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
    return np.stack(Xs).astype(np.float32), np.stack(Ys).astype(np.float32)

def train(X, Y, seed, steps=3000, dim=624):
    torch.manual_seed(seed); np.random.seed(seed % (2**31))
    net = nn.Sequential(nn.Linear(dim,256), nn.ReLU(), nn.Linear(256,256), nn.ReLU(), nn.Linear(256,45))
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X); n=len(X)
    for it in range(steps):
        idx = np.random.RandomState(seed%40000*1000+it).choice(n,256,replace=True)
        q = net(Xt[idx])
        v = torch.from_numpy(Y[idx,:12]) > -1e8
        loss = F.cross_entropy(q[:,:12]*v.float(), torch.from_numpy(Y[idx,:12].argmax(1))) \
             + F.mse_loss(q[:,12:45], torch.from_numpy(Y[idx,12:45]))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.0); opt.step()
    return net

def eval_arm(sdb, net, arm, n=1000):
    bc = make_bc451(sdb); wins=[]; jd=collections.Counter()
    for gi in range(n):
        rng = random.Random(sdb*1000+gi); base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u(game, p):
            if p.identity != 'zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            a, pick, q = full_mask(game, p, bc, cards)
            if a is None: return False
            tgs = _lt(game,p,pick)
            if pick.name in ('sha','juedou','guohe','shunshou') and len(tgs)>=1:
                if arm in ('A','Az'):
                    X = encode624(game,p,cards,pick)
                    if arm=='Az':
                        X = X.copy(); X[459:474]=0.0
                    with torch.no_grad(): qa = net(torch.from_numpy(X).unsqueeze(0))[0]
                    tri = qa[12:15]
                    j = int(torch.argmax(tri).item()); jd[j]+=1
                    sel=[]
                    if j==0: sel=[tgs[0]]
                    elif j==1 and len(tgs)>=2: sel=[tgs[1]]
                    elif j==2: sel=[p]
                elif arm=='B':
                    sel=[tgs[0]]
                else:
                    en=[x for x in game.alive_players() if x.identity!='zhu']
                    tag={id(x) for x in tgs}; eo=[x for x in en if id(x) in tag]
                    sel=[min(eo,key=lambda x:(x.hp,x.seat))] if eo else []
            else:
                bits = tuple(1 if float(q[12+3*a+j])>0.0 else 0.0 for j in range(3))
                sel,_ = legal_sel_v2(game,p,pick,bits)
            if not sel: return False
            game.use_card(p,pick,sel,as_card=pick); return True
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner=='zhu'))
    return wins, jd

def mcn(b,c):
    n=b+c
    return 1.0 if n==0 else min(1.0, 2*sum(comb(n,i) for i in range(min(b,c)+1))/(2**n))
def cmp(nm, wa, wb, seed=7700):
    n=len(wa); d=[x-y for x,y in zip(wa,wb)]
    rng=random.Random(seed); bs=sorted(sum(rng.choice(d) for _ in d)/n for _ in range(4000))
    c11=sum(1 for x,y in zip(wa,wb) if x==1 and y==1)
    c10=sum(1 for x,y in zip(wa,wb) if x==1 and y==0)
    c01=sum(1 for x,y in zip(wa,wb) if x==0 and y==1)
    c00=n-c11-c10-c01
    pt=100.0*(sum(wa)-sum(wb))/n
    print(f"  [{nm}] A={100*sum(wa)/n:.1f}% B={100*sum(wb)/n:.1f}% Δ={pt:+.2f}pt "
          f"CI[{100*bs[50]:+.2f},{100*bs[3950]:+.2f}] 2×2({c11},{c10},{c01},{c00}) p={mcn(c10,c01):.2e}", flush=True)
    return dict(nm=nm, a=100*sum(wa)/n, b=100*sum(wb)/n, pt=pt,
                lo=100*bs[50], hi=100*bs[3950], cnt=[c11,c10,c01,c00], p=mcn(c10,c01))

def main():
    X, Y = build(20261127, 3000)
    print(f"训练样本 N={len(X)}  d={X.shape[1]}", flush=True)
    y0 = (Y[:,12:15][:,0] > 0.5).mean()
    print(f"教师标签 位0 占比={100*y0:.1f}% 位1={100*(Y[:,13]>0.5).mean():.1f}% 位2={100*(Y[:,14]>0.5).mean():.1f}%", flush=True)

    res = []
    for ts in (20261127, 20281127, 20291227):
        net = train(X, Y, ts)
        # 训练集拟合
        with torch.no_grad(): qt = net(torch.from_numpy(X[:3000])).numpy()
        ok=tot=0; jd=collections.Counter()
        for i in range(len(qt)):
            nz = np.nonzero(Y[i,12:45]>0.5)[0]
            if len(nz)!=1: continue
            jt = nz[0]%3; jd[jt]+=1
            if int(np.argmax(qt[i,12:15]))==jt: ok+=1
            tot+=1
        maj = 100*max(jd.values())/max(1,tot)
        print(f"\n=== 训练种子 {ts}: 训练集 j 复现={100*ok/max(1,tot):.1f}% (多数类 {maj:.1f}%) ===", flush=True)
        for sdb,nm in ((20261127,'s1'),(20281127,'s2')):
            wA, jdA = eval_arm(sdb,net,'A')
            wB, _   = eval_arm(sdb,net,'B')
            wC, _   = eval_arm(sdb,net,'C')
            wAz,_   = eval_arm(sdb,net,'Az')
            s = sum(jdA.values())
            print(f"  {nm}: A={100*sum(wA)/1000:.1f}% B={100*sum(wB)/1000:.1f}% C={100*sum(wC)/1000:.1f}% Az={100*sum(wAz)/1000:.1f}%  "
                  f"eval j分布 位0={100*jdA.get(0,0)/max(1,s):.1f}% 位1={100*jdA.get(1,0)/max(1,s):.1f}% 位2={100*jdA.get(2,0)/max(1,s):.1f}%", flush=True)
            res.append(cmp(f'{ts} {nm} A-vs-B', wA, wB, 8100))
            res.append(cmp(f'{ts} {nm} A-vs-Az', wA, wAz, 8300))
    json.dump(res, open('data_rl/p53x_ms.json','w'), ensure_ascii=False, indent=1)
    print("\n[done] data_rl/p53x_ms.json", flush=True)


if __name__ == '__main__':
    main()
