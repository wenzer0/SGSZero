# -*- coding: utf-8 -*-
"""P137 正确前瞻诊断：真实中局 fan 位决策点；每动作多次 rollout；比较实际动作 vs 最优动作的胜率。"""
import sys, copy, random, json
sys.path.insert(0,'.')
from engine.fullrule_gym import new_game
from engine.ai import RuleAI
from engine.p130_douzero_fullrule import legal_cards
from engine.p135_dqn_fair import shuffled_idents, HP_BONUS

N_POINTS=30; ROLLOUTS=20
rows=[]
for s in range(900000,900200):
    if len(rows)>=N_POINTS: break
    idents=shuffled_idents(s)
    g=new_game(s,4,deck_kind='full',idents=idents,zhu_hp_bonus=HP_BONUS)
    pol=RuleAI(rng=random.Random(s)); g.strat=pol
    # 不跑 phaseLoop（多数局会直接 over）；手动发牌构造未结束中局
    for q in g.players:
        for _ in range(4):
            if g.pile: q.hand.append(g.pile.pop())
    fans=[q for q in g.alive_players() if q.identity=='fan' and len(q.hand)>0]
    if not fans: continue
    me=fans[0]
    cards=legal_cards(g,me)
    if len(cards)<2: continue
    # 规则 AI 实际选的动作：用引擎的 use_phase_action 记录真正打出的牌
    snap=copy.deepcopy(g); snap.strat=RuleAI(rng=random.Random(s))
    sme=[q for q in snap.players if q.seat==me.seat][0]
    snap.recorder=None
    before=list((c.name,c.number,c.suit) for c in sme.hand)
    try: snap.strat.use_phase_action(snap,sme)
    except Exception: pass
    after=list((c.name,c.number,c.suit) for c in sme.hand)
    # 找消失的牌（多重集差）
    from collections import Counter
    used=list((Counter(before)-Counter(after)).elements())
    actual=used[0][0] if used else None
    # 每个候选动作 ROLLOUTS 次，不同 rng 种子
    per=[]
    for c0 in cards:
        wins=0
        for k in range(ROLLOUTS):
            try:
                gg=copy.deepcopy(g)
                pp=[q for q in gg.players if q.seat==me.seat][0]
                c2=None
                for cc in pp.hand:
                    if (cc.name,cc.number,cc.suit)==(c0.name,c0.number,c0.suit): c2=cc;break
                if c2 is None: continue
                gg.use_card(pp,c2,[],as_card=c2)
                gg.strat=RuleAI(rng=random.Random(1000*k+s))
                gg.phaseLoop(max_rounds=40)
                if not gg.over: gg.check_result()
                if gg.winner=='fan': wins+=1
            except Exception: continue
        per.append({'card':c0.name,'wins':wins,'n':ROLLOUTS,'rate':wins/ROLLOUTS})
    if not per: continue
    best=max(per,key=lambda x:x['rate'])
    # 实际动作的 rollout 胜率
    act_rate=next((x['rate'] for x in per if x['card']==actual),None)
    rows.append({'seed':s,'actual':actual,'best':best['card'],'bestRate':round(best['rate'],3),
                 'actualRate':round(act_rate,3) if act_rate is not None else None,
                 'gain':round(best['rate']-(act_rate if act_rate is not None else 0),3),
                 'agree':actual==best['card'],'nCands':len(per)})

n=len(rows)
valid=[r for r in rows if r['actualRate'] is not None]
gains=[r['gain'] for r in valid]
print(f'points={n} valid(actual可识别)={len(valid)} agreeRate={sum(1 for r in rows if r["agree"])/max(1,n):.3f}')
print(f'最优-实际 平均胜率提升={sum(gains)/max(1,len(gains)):+.3f} (n={len(gains)})')
print(f'实际动作可识别率={len(valid)}/{n}')
json.dump({'points':n,'valid':len(valid),'agreeRate':sum(1 for r in rows if r['agree'])/max(1,n),
           'meanGain':sum(gains)/max(1,len(gains)),'rolloutsPerAction':ROLLOUTS,'detail':rows},
          open('engine/output/_p137b_lookahead_fixed.json','w'),ensure_ascii=False,indent=1)
