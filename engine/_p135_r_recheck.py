# -*- coding: utf-8 -*-
"""P135 R 臂复现：规则 AI 接管 seat0，其余 RuleAI，同 shuffled_idents + 公平底座。"""
import sys, random, json
sys.path.insert(0,'.')
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS
from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import DQNPolicy

seeds=list(range(900000,900200))
# 方式1：DQNPolicy(net=None, target_seats={0}) —— 非 target 座位继承 RuleAI，target 座位因 net=None 也走 super()=RuleAI
rows=[]
for s in seeds:
    idents=shuffled_idents(s)
    g=new_game(s,4,deck_kind='full',idents=idents,zhu_hp_bonus=HP_BONUS)
    pol=DQNPolicy(rng=random.Random(1234),net=None,target=None,target_seats={0},explore=False,eps=0.0)
    g.strat=pol
    g.phaseLoop(max_rounds=40)
    if not g.over: g.check_result()
    me=[p for p in g.players if getattr(p,'seat',-1)==0][0]
    rows.append((s,me.identity, g.winner==me.identity if g.winner else None))
from collections import Counter
won=sum(1 for _,_,w in rows if w)
ident_n=Counter(i for _,i,_ in rows); ident_w=Counter(i for _,i,w in rows if w)
print('R重放方式1: all',won,'/200=',round(won/200,3),'| zhu',ident_w['zhu'],'/',ident_n['zhu'],'zhong',ident_w['zhong'],'/',ident_n['zhong'],'fan',ident_w['fan'],'/',ident_n['fan'])
