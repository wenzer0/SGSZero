# -*- coding: utf-8 -*-
"""P50x 只读复算：①件A实际改变率 ②label基准差异源 ③泄漏维消融 ④按目标位组织的正确特征"""
import os, sys, random, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from p50_ab import legal_sel_v2
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SINGLE = ('sha', 'juedou', 'guohe', 'shunshou')
def enemies(g, p): return [q for q in g.alive_players() if q.identity != 'zhu']
def pick_l1(g, p, tgs):
    en = enemies(g, p); tag = {id(q) for q in tgs}
    eo = [q for q in en if id(q) in tag]
    return min(eo, key=lambda q: (q.hp, q.seat)) if eo else None

# ---------------- ① 件A 实际改变率 ----------------
def part1():
    bc = make_bc451(20261127)
    tot = chg = 0; bits_pat = {}
    for gi in range(1000):
        rng = random.Random(20261127*1000+gi)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
        og = base.use_phase_action
        def u_phase(game, p):
            nonlocal tot, chg
            if p.identity != 'zhu': return og(game,p)
            if not (getattr(p,'hand',[]) or []): return og(game,p)
            cards = act_choices(p)
            if not cards: return og(game,p)
            n_card = len(cards)
            with torch.no_grad():
                q = bc(torch.from_numpy(seq_encode(game,p,1)[0]).unsqueeze(0), head='policy')[0]
            mm = torch.full((12,), -1e9)
            for k in range(n_card): mm[k]=0.0
            mm[11]=0.0
            a = int(torch.argmax(q[:12]+mm).item())
            if a==11 or a>=n_card: return False
            pick = cards[a]
            bits = tuple(1 if float(q[12+3*a+j])>0.0 else 0.0 for j in range(3))
            if pick.name in SINGLE:
                tgs = _lt(game,p,pick)
                if len(tgs)>=2:
                    tot += 1
                    bits_pat[bits] = bits_pat.get(bits,0)+1
                    sel, kind = legal_sel_v2(game,p,pick,bits)
                    if id(sel[0]) != id(tgs[0]): chg += 1
            return False
        base.use_phase_action=u_phase; g.strat=base
        g.run_full_game(max_rounds=100)
    print("=== ① 件A 实际改变率（BC 臂, 1000 局, s1）===")
    print(f"  可改变决策点(单目标牌且 len(tgs)>=2) = {tot}")
    print(f"  实际 sel 偏离 tgs[0] 的次数 = {chg}  改变率 = {100*chg/max(1,tot):.2f}%")
    top = sorted(bits_pat.items(), key=lambda kv:-kv[1])[:5]
    print(f"  BC 输出 bits 前 5 种模式: {top}")
    return tot, chg

# ---------------- ② label 基准差异 ----------------
def part2():
    print("\n=== ② label 基准：真实对局 vs 受控网格 ===")
    for mode in ('real','grid'):
        same = tot = 0; tie = 0
        for gi in range(600):
            rng = random.Random(20261127*1000+gi)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal'); g.recorder=None
            if mode=='grid':
                deck = C.build_full_deck()
                g.setup(); zhu = g.zhu
                nn_ = rng.randint(1,8)
                hand=[deck[rng.randrange(len(deck))] for _ in range(nn_)]
                ss={}
                for c in hand: ss.setdefault(c.name,c)
                zhu.hand=list(ss.values())[:11]
                zhu.hp=rng.randint(1,zhu.maxHp)
                for q in g.alive_players():
                    if q.identity!='zhu':
                        q.hp=rng.randint(1,q.maxHp)
                        hh=[deck[rng.randrange(len(deck))] for _ in range(rng.randint(1,6))]
                        s2={}
                        for c2 in hh: s2.setdefault(c2.name,c2)
                        q.hand=list(s2.values())[:8]
                cards=act_choices(zhu); hit=None
                for c in cards:
                    if c.name in SINGLE:
                        t=_lt(g,zhu,c)
                        if len(t)>=2: hit=(c,t); break
                if hit is None: continue
                c,tgs=hit; hl=pick_l1(g,zhu,tgs)
                if hl is None: continue
                tot+=1; same += int(id(hl)==id(tgs[0]))
                tie += int(len({q.hp for q in tgs})==1)
                continue
            og=base.use_phase_action
            def u_phase(game,p):
                nonlocal same,tot,tie
                if p.identity!='zhu': return og(game,p)
                if not (getattr(p,'hand',[]) or []): return og(game,p)
                cards=act_choices(p)
                if not cards: return og(game,p)
                for c in cards:
                    if c.name in SINGLE:
                        t=_lt(game,p,c)
                        if len(t)>=2:
                            hl=pick_l1(game,p,t)
                            if hl is not None:
                                tot+=1; same += int(id(hl)==id(t[0]))
                                tie += int(len({q.hp for q in t})==1)
                            return False
                return og(game,p)
            base.use_phase_action=u_phase; g.strat=base
            g.run_full_game(max_rounds=100)
        print(f"  [{mode}] N={tot}  P(L1==tgs[0])={100*same/tot:.1f}%  "
              f"P(两目标hp相等)={100*tie/tot:.1f}%")
part1(); part2()
