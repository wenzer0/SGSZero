# -*- coding: utf-8 -*-
"""P60x-3：共态集按「该决策点是否有 >=2 合法目标」分层。
预期：单目标层三臂必然同选（100%），双目标层才是真信号。"""
import os, sys, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch
from p54b_repro import build_train, train_student
from p40a_respond import make_bc451
from p51_ab import encode624
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
SEED_SC = 20261127

def run_strat(sdb, net, arm, n=80):
    """逐局记录 (哈希, seat, 合法目标数, 是否单目标牌)"""
    bc = make_bc451(sdb); out=[]
    for gi in range(n):
        sd = sdb*1000+gi
        rng = __import__('random').Random(sd); base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action; rows=[]
        def u(game, p):
            if p.identity!='zhu': return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            s2 = seq_encode(game,p,1)[0]
            import hashlib
            h = hashlib.md5(s2.tobytes()).hexdigest()
            x2 = torch.from_numpy(s2).unsqueeze(0)
            with torch.no_grad(): q = bc(x2, head='policy')[0]
            nc=len(cards); m0=torch.full((12,),-1e9)
            for k in range(nc): m0[k]=0.0
            m0[11]=0.0
            if p.hp>=p.maxHp:
                for k in range(nc):
                    if cards[k].name=='tao': m0[k]=-1e9
            a=int(torch.argmax(q[:12]+m0).item())
            if a==11 or a>=nc: return False
            pick=cards[a]; tgs=_lt(game,p,pick)
            is_single = pick.name in ('sha','juedou','guohe','shunshou')
            nt = len(tgs)
            if is_single and nt>=2:
                if arm=='A':
                    X=encode624(game,p,cards,pick)
                    with torch.no_grad(): qa=net(torch.from_numpy(X).unsqueeze(0))[0]
                    j=int(torch.argmax(qa[12:15]).item())
                    sel=[tgs[0]] if j==0 else ([tgs[1]] if j==1 else [p])
                elif arm=='B': sel=[tgs[0]]
                else:
                    en=[x for x in game.alive_players() if x.identity!='zhu']
                    tag={id(x) for x in tgs}; eo=[x for x in en if id(x) in tag]
                    sel=[min(eo,key=lambda x:(x.hp,x.seat))] if eo else []
                rows.append((h, sel[0].seat if sel else -1, 'DUAL', nt))
            elif is_single and nt==1:
                sel=[tgs[0]]; rows.append((h, tgs[0].seat, 'SINGLE', 1))
            else:
                bits=(1.0,1.0,0.0); sel,_=legal_sel_v2(game,p,pick,bits)
                if sel: rows.append((h, sel[0].seat if sel[0] is not p else -1, 'OTHER', nt))
            if not sel: return False
            game.use_card(p,pick,sel,as_card=pick); return True
        base.use_phase_action=u; g.strat=base
        g.run_full_game(max_rounds=100); out.append(rows)
    return out

X,Yc,J = build_train(SEED_SC, n=1200); X,Yc,J = X[:4000],Yc[:4000],J[:4000]
net, jacc, *_ = train_student(X,Yc,J,SEED_SC,steps=1500)
print(f"j_acc={100*jacc:.1f}%\n")
rA=run_strat(SEED_SC,net,'A'); rB=run_strat(SEED_SC,net,'B'); rC=run_strat(SEED_SC,net,'C')

def strat_agree(x, y, lab):
    by=collections.Counter(); ag=collections.Counter()
    for g1,g2 in zip(x,y):
        m1={h:(s,k) for h,s,k,_ in g1}
        m2={h:(s,k) for h,s,k,_ in g2}
        for h in set(m1)&set(m2):
            k = m1[h][1]
            by[k]+=1
            if m1[h][0]==m2[h][0]: ag[k]+=1
    print(f"[{lab}]")
    for k in ('DUAL','SINGLE','OTHER'):
        if by[k]:
            print(f"    {k}: {ag[k]}/{by[k]} = {100*ag[k]/by[k]:.1f}%")
    tot=sum(by.values()); a=sum(ag.values())
    print(f"    合计: {a}/{tot} = {100*a/max(1,tot):.1f}%")

print("=== 分层一致率（共态集）===")
strat_agree(rA, rC, 'A vs C')
strat_agree(rB, rC, 'B vs C')
strat_agree(rA, rB, 'A vs B')
