# -*- coding: utf-8 -*-
"""P135 归因诊断：DQN 的 fan 位短板是否来自「目标选择逻辑」而非选牌。
不训练，加载 w1_final.pt，只替换 _targets_for：[:1] vs 规则集火(优先zhu/低血)。"""
import sys, random, json
sys.path.insert(0,'.')
from engine.p130_douzero_fullrule import DQNPolicy
from engine.p102_douzero import DAMAGE_TRICKS, SINGLE_TARGET_TRICKS
from engine.p135_dqn_fair import run_eval
import engine.p130_douzero_fullrule as M

W='engine/output/p135_w1_final.pt'
seeds=list(range(900000,900200))

orig=DQNPolicy._targets_for

def focused(self, game, p, card):
    """规则式集火目标：优先主公、低血、手牌少。"""
    n=getattr(card,'name','')
    if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
        es=[q for q in game.alive_players() if q is not p]
        es.sort(key=lambda q: (q.identity!='zhu', q.hp, q.countCards('h')))
        return es[:1]
    return []

rows={}
for mode,fn in [('current',orig),('focused',focused)]:
    DQNPolicy._targets_for=fn
    r=run_eval(W,seeds)
    rows[mode]=r
    won=sum(1 for x in r if x['won'])
    fan=[x for x in r if x['identity']=='fan']; fw=sum(1 for x in fan if x['won'])
    zhu=[x for x in r if x['identity']=='zhu']; zw=sum(1 for x in zhu if x['won'])
    print(f'{mode:9s}: all {won}/200={won/200:.3f} | zhu {zw}/{len(zhu)} | fan {fw}/{len(fan)}={fw/len(fan):.3f}')
DQNPolicy._targets_for=orig
json.dump({k:{'all':sum(1 for x in v if x['won']),'fan':sum(1 for x in v if x['identity']=='fan' and x['won'])} for k,v in rows.items()},
          open('engine/output/_p135_target_diag.json','w'),ensure_ascii=False,indent=1)
