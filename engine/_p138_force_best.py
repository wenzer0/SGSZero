# -*- coding: utf-8 -*-
"""决定性验证：fan 位搜索选出的「最优动作」强制接入完整对局，胜率是否变化。
区分两假说：(A) fan 胜负对出牌动作不敏感 (B) P138 的搜索 wiring/seed 问题。"""
import sys, copy, random, json
sys.path.insert(0,'.')
from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import legal_cards
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS

class ForceBest(RuleAI):
    """fan 位 seat0 出牌阶段：对候选做 20 rollout 选最优；其余规则 AI。"""
    def __init__(self,rng=None,rollouts=20,seed_base=0):
        super().__init__(rng=rng); self.rollouts=rollouts; self.seed_base=seed_base
        self.n_dec=0; self.changed=0
    def _wr(self,game,p,card):
        won=0
        for r in range(self.rollouts):
            try:
                gg=copy.deepcopy(game); pp=[q for q in gg.players if q.seat==p.seat][0]
                c2=None
                for cc in pp.hand:
                    if (cc.name,cc.number,cc.suit)==(card.name,card.number,card.suit): c2=cc;break
                if c2 is None: continue
                gg.use_card(pp,c2,[],as_card=c2)
                gg.strat=RuleAI(rng=random.Random(self.seed_base*131+r))
                gg.phaseLoop(max_rounds=20)
                if not gg.over: gg.check_result()
                if gg.winner=='fan': won+=1
            except Exception: continue
        return won/max(1,self.rollouts)
    def use_phase_action(self,game,p):
        if getattr(p,'seat',-1)!=0 or getattr(p,'identity',None)!='fan':
            return super().use_phase_action(game,p)
        cards=legal_cards(game,p)
        if not cards: return super().use_phase_action(game,p)
        try:
            # 规则 AI 实际选
            snap=copy.deepcopy(game); snap.strat=RuleAI(rng=random.Random(self.seed_base))
            sme=[q for q in snap.players if q.seat==0][0]
            from collections import Counter
            b4=Counter((c.name,c.number,c.suit) for c in sme.hand)
            snap.strat.use_phase_action(snap,sme)
            af=Counter((c.name,c.number,c.suit) for c in sme.hand)
            used=list((b4-af).elements()); actual=used[0][0] if used else None
            # 搜索最优
            rates=[(c,self._wr(game,p,c)) for c in cards]
            best=max(rates,key=lambda x:x[1])
            self.n_dec+=1
            if actual is not None and best[0].name!=actual: self.changed+=1
            c=best[0]
            self._play(game,p,([c],None),self._targets_for(game,p,c))
            return True
        except Exception:
            return super().use_phase_action(game,p)

def run(mode):
    won=fanwon=fann=0; dec=chg=0
    for s in range(900000,900060):
        idents=shuffled_idents(s)
        g=new_game(s,4,deck_kind='full',idents=idents,zhu_hp_bonus=HP_BONUS)
        pol=ForceBest(rng=random.Random(s),seed_base=s) if mode=='best' else RuleAI(rng=random.Random(s))
        g.strat=pol
        try: g.phaseLoop(max_rounds=40)
        except Exception: pass
        if not g.over:
            try: g.check_result()
            except Exception: pass
        me=[q for q in g.players if q.seat==0][0]
        if getattr(me,'identity',None)=='fan': fann+=1; fanwon+= 1 if g.winner=='fan' else 0
        if mode=='best': dec+=pol.n_dec; chg+=pol.changed
    return fanwon,fann,dec,chg
for mode in ('rule','best'):
    fw,fn,dec,chg=run(mode)
    print(f'{mode:5s}: fan {fw}/{fn}={fw/max(1,fn):.3f}' + (f' decisions={dec} changed={chg}' if mode=='best' else ''))
