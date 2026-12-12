# -*- coding: utf-8 -*-
"""P132 深度诊断：封顶到底来自哪里。逐项中和规则AI偏置，看阵营胜率是否变化。只读，不改基线文件。"""
import sys, random
sys.path.insert(0, '.')
from collections import Counter
import engine.ai as A
from engine.ai import RuleAI
from engine.fullrule_gym import new_game
from engine.cards import Card as C
from engine import ai_rules as R
from engine import skills as S

ORIG = {k: getattr(A.RuleAI, k) for k in ('_sha_targets','_best_target_cards','respond','use_phase_action')}

def neutral_sha(self, game, p):
    es = self._enemies(game, p); out = []; sample = C('sha','spade',5)
    for q in es:
        if not p.inRange(q) or S.invalid_target(game,p,q): continue
        if R.cannot_damage(game,p,q,sample): continue
        out.append(q)
    out.sort(key=lambda q: -R.sha_target_score(p,q,game))
    healers=[q for q in out if self._is_self_healer(q)]
    return healers if healers else out

def neutral_respond(self, game, p, card_spec, prompt='', evt='respond'):
    """把 aggression 0.7 改为 1.0：总是出闪/杀，消除随机放水"""
    old=self.aggression; self.aggression=1.0
    try: return ORIG['respond'](self,game,p,card_spec,prompt,evt)
    finally: self.aggression=old

def run(patch):
    for k,fn in ORIG.items(): setattr(A.RuleAI,k,fn)
    if 'sha' in patch: A.RuleAI._sha_targets=neutral_sha
    if 'respond' in patch: A.RuleAI.respond=neutral_respond
    if 'noagg' in patch:
        # aggression=0.3（少出杀）看是否反过来
        orig_init=A.RuleAI.__init__
        def init03(self,rng=None,aggression=0.7): orig_init(self,rng,0.3)
        A.RuleAI.__init__=init03
    cw=Counter()
    for s in range(900000,900200):
        g=new_game(s,4,deck_kind='full')
        pool=['zhu','zhong','fan','fan']; random.Random(s+7777).shuffle(pool)
        for pl,ident in zip(g.players,pool):
            pl.identity=ident; pl.camp='zhu' if ident in ('zhu','zhong') else 'fan'
        g.strat=RuleAI(rng=random.Random(s)); g.phaseLoop(max_rounds=40)
        if not g.over: g.check_result()
        cw[g.winner]+=1
    return cw

if __name__=='__main__':
    for name,patch in [('baseline',()),('neutral_sha',('sha',)),('respond_always',('respond',)),('agg03',('noagg',))]:
        c=run(patch); print(f'{name:16s}: fan={c["fan"]}/200 zhu={c["zhu"]}/200')
