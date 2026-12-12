# -*- coding: utf-8 -*-
"""
engine/effects.py - card effect resolution (rebuilt: standard + Junzheng + Binglin)

Sources: 规则事实表_v2 (standard cards) + 军争牌事实表 (extra.js) + Binglin replacePile.
Key rules (verified against the source):
- Slash: usable:1, in range, single target, blockable by Dodge (response must be 'shan'), 1 damage if not dodged; Wushuang needs 2 Dodges, Tieqi skips the Dodge
- Dodge: notarget response, result='shaned'
- Peach: usable when damaged, recover(1); savable while dying
- Wine: on yourself in the play phase, next Slash this turn deals +1; while dying it heals 1 as a Peach
- Fire/Thunder Slash: elemental damage (conducts through Iron Chain)
- Tricks: Wugu / Taoyuan / Nanman / Wanjian / Juedou / Wuzhong / Shunshou / Guohe / Jiedao / Wuxie / Huogong / Tiesuo
- Delayed: Le (heart succeeds) / Shandian (spade 2-9 fails, 3 thunder damage) / Bingliang (non-club skips the draw) / Binglin Chengxia (non-diamond discards equipment or takes 1)
- Binglin-only: Shuiyan Qijun / Luojing Xiashi / Baiyi Dujiang / Catapult

Entry points: run_card(game, ev) for active use; run_delay(game, card, p) for delayed judgement.
"""

from .cards import T_EQUIP

# ------------------------------------------------------------------
# run_card: resolution of actively using one card
# ------------------------------------------------------------------
def run_card(game, ev):
    p = ev['player']
    card = ev['card']
    targets = ev['targets']
    name = card.name

    # ---- basic cards ----
    if name == 'sha':
        for t in targets:
            if not t.alive or game.over:
                break
            resolve_sha(game, p, t, card, ev)
    elif name == 'tao':
        for t in targets:
            if t.alive:
                game.recover(t, 1)
    elif name == 'shan':
        pass  # response card, never actively used
    elif name == 'jiu':
        # Wine (extra.js L48+): on yourself while dying = heal 1; otherwise in the play phase = next Slash this turn +1
        if p.hp <= 0:
            game.recover(p, 1)
        else:
            p.storage_jiu = getattr(p, 'storage_jiu', 0) + 1

    # ---- tricks ----
    elif name == 'wuzhong':
        p.hand.extend(game.draw_top(2))
    elif name == 'wugu':
        resolve_wugu(game, p, targets, card)
    elif name == 'taoyuan':
        for t in targets:
            if t.alive and t.hp < t.maxHp:
                game.recover(t, 1)
    elif name == 'nanman':
        for t in targets:
            if not t.alive or game.over:
                break
            respond = game.ask_respond(t, {'name': 'sha'}, prompt='Nanman Invasion: please play a [Slash]')
            if not respond:
                game.damage(t, 1, source=p, card=card)
    elif name == 'wanjian':
        for t in targets:
            if not t.alive or game.over:
                break
            respond = game.ask_respond(t, {'name': 'shan'}, prompt='Wanjian Qifa: please play a [Dodge]')
            if not respond:
                game.damage(t, 1, source=p, card=card)
    elif name == 'juedou':
        resolve_juedou(game, p, targets, card)
    elif name == 'shunshou':
        for t in targets:
            if not t.alive:
                break
            if 'qianxun' in t.skills:  # Qianxun: cannot be the target of Shunshou
                continue
            cardx = game.choose_card_from(t, p, area='hejsx', prompt='Shunshou Qianyang: choose a card to take')
            if cardx:
                if cardx in t.hand:
                    t.hand.remove(cardx)
                    p.hand.append(cardx)
                    game.lost_hand_card(t)
                else:
                    t.equips = {k: v for k, v in t.equips.items() if v is not cardx}
                    p.hand.append(cardx)
                    game.lost_equip_card(t, cardx)
    elif name == 'guohe':
        for t in targets:
            if not t.alive:
                break
            cardx = game.choose_card_from(t, p, area='hejsx', prompt='Guohe Chaiqiao: choose a card to discard')
            if cardx:
                if cardx in t.hand:
                    t.hand.remove(cardx)
                    game.lost_hand_card(t)
                else:
                    t.equips = {k: v for k, v in t.equips.items() if v is not cardx}
                    game.lost_equip_card(t, cardx)
                game.discard.append(cardx)
    elif name == 'jiedao':
        resolve_jiedao(game, p, targets, card)
    elif name == 'wuxie':
        pass  # Wuxie is a response card, never actively used

    # Junzheng tricks
    elif name == 'huogong':
        # Huogong: the target reveals a hand card, you discard one of the same suit -> 1 fire damage to them
        for t in targets:
            if not t.alive or t.countCards('h') == 0:
                continue
            shown = t.hand[0]
            same_suit = [c for c in p.hand if c.suit == shown.suit]
            if same_suit:
                disc = same_suit[0]
                p.hand.remove(disc)
                game.discard.append(disc)
                game.damage(t, 1, source=p, nature='fire', card=card)
    elif name == 'tiesuo':
        # Tiesuo Lianhuan: 1-2 targets linked / unlinked
        for t in targets:
            if t.alive:
                t.link()

    # Binglin-only tricks
    elif name == 'shuiyanqijuny':
        resolve_shuiyanqijuny(game, p, targets, card)
    elif name == 'luojingxiashi':
        for t in targets:
            if t.alive and t.hp < t.maxHp:
                game.damage(t, 1, source=p, card=card)
    elif name == 'baiyidujiang':
        # Baiyi Dujiang: against the landlord, draw up to the largest hand at the table (simplified)
        for t in targets:
            if t.alive and t.identity == 'zhu':
                mx = max(pl.countCards('h') for pl in game.alive_players())
                while t.countCards('h') < mx:
                    t.hand.extend(game.draw_top(1))

    # ---- delayed tricks (actively placed into the judgement area) ----
    elif name in ('lebu', 'shandian', 'binglinchengxia', 'bingliang'):
        if targets:
            t = targets[0]
            if name == 'lebu' and 'qianxun' in t.skills:  # Qianxun blocks Le
                return
            if card in p.hand:
                p.hand.remove(card)
                game.lost_hand_card(p)
            t.judge_area.append(card)

    # ---- equipment ----
    elif card.cardtype == T_EQUIP:
        resolve_equip(game, p, card)


# ------------------------------------------------------------------
# Slash resolution
# ------------------------------------------------------------------
def resolve_sha(game, attacker, target, card, ev):
    """Slash against one target: Dodge response -> hit/miss -> damage. Includes Junzheng equipment passives."""
    if 'kongcheng' in target.skills and target.countCards('h') == 0:
        return
    # Tengjia: a normal Slash does nothing to you (Junzheng extra.js tengjia1 L743)
    teng = target.getEquip('equip2')
    is_normal_sha = not (card.nature or [])
    if teng and teng.name == 'tengjia' and is_normal_sha:
        return
    # Zhuque Yushan: a normal Slash counts as a Fire Slash (zhuque_skill L902)
    w = attacker.getEquip('equip1')
    nature = card.nature or None
    if w and w.name == 'zhuque' and not (nature or []):
        nature = 'fire'
    if ev.get('directHit') and target in ev.get('direct_hit_targets', [target]):
        hit = True
    else:
        shan_required = ev.get('shanRequired', {})
        req = shan_required.get(target.id, 1)
        shaned = 0
        while shaned < req and target.alive:
            respond = game.ask_respond(target, {'name': 'shan'}, prompt='Play a [Dodge] against the [Slash]', evt='sha')
            if respond:
                shaned += 1
            else:
                break
        hit = shaned < req
    if hit:
        dmg = ev.get('baseDamage', 1)
        jiu = getattr(attacker, 'storage_jiu', 0)
        if jiu > 0:
            dmg += 1
            attacker.storage_jiu = 0
        # Guding Dao: a Slash deals +1 damage to a target with no hand cards (guding_skill L717)
        gw = attacker.getEquip('equip1')
        if gw and gw.name == 'guding' and target.countCards('h') == 0:
            dmg += 1
        # Tengjia: +1 fire damage (tengjia2 L788)
        if teng and teng.name == 'tengjia' and 'fire' in (nature or []):
            dmg += 1
        game.damage(target, dmg, source=attacker, nature=nature, card=card)


# ------------------------------------------------------------------
# Wugu Fengdeng: reveal N cards from the top, each player takes 1
# ------------------------------------------------------------------
def resolve_wugu(game, p, targets, card):
    n = max(1, len(game.alive_players()))
    revealed = game.draw_top(n)
    if not revealed:
        return
    for t in targets:
        if not t.alive or not revealed:
            break
        pick = game.choose_one_of(t, revealed, prompt='Wugu Fengdeng: choose a card to take')
        if pick in revealed:
            revealed.remove(pick)
            t.hand.append(pick)
    game.discard.extend(revealed)


# ------------------------------------------------------------------
# Juedou: alternating Slashes
# ------------------------------------------------------------------
def resolve_juedou(game, p, targets, card):
    if not targets:
        return
    t = targets[0]
    if not t.alive:
        return
    current, other = t, p
    while True:
        if game.over or not current.alive or not other.alive:
            return
        acted = game.ask_respond(current, {'name': 'sha'}, prompt='Juedou: please play a [Slash]')
        if not acted:
            game.damage(current, 1, source=other, card=card)
            return
        current, other = other, current


# ------------------------------------------------------------------
# Jiedao Sharen: the weapon holder must Slash, otherwise you take their weapon
# ------------------------------------------------------------------
def resolve_jiedao(game, p, targets, card):
    if len(targets) < 2:
        return
    holder, vic = targets[0], targets[1]
    acted = game.ask_use_sha(holder, vic, prompt='Jiedao Sharen: use a [Slash] on the target?')
    if not acted:
        w = holder.getEquip('equip1')
        if w:
            holder.equips = {k: v for k, v in holder.equips.items() if v != w}
            p.hand.append(w)


# ------------------------------------------------------------------
# Shuiyan Qijun (Binglin): up to 2 targets take 1 thunder each; the first discards 1, the rest draw 1
# ------------------------------------------------------------------
def resolve_shuiyanqijuny(game, p, targets, card):
    first = True
    for t in targets:
        if not t.alive:
            continue
        game.damage(t, 1, source=p, nature='thunder', card=card)
        if t.alive:
            if first:
                c = game.choose_card_from(t, p, area='hejsx', prompt='Shuiyan Qijun: discard a card', force=True)
                if c:
                    if c in t.hand:
                        t.hand.remove(c)
                        game.lost_hand_card(t)
                    else:
                        t.equips = {k: v for k, v in t.equips.items() if v is not c}
                        game.lost_equip_card(t, c)
                    game.discard.append(c)
                first = False
            else:
                t.hand.extend(game.draw_top(1))


# ------------------------------------------------------------------
# equipment (equip / replace)
# ------------------------------------------------------------------
def resolve_equip(game, p, card):
    st = card.subtype
    if card in p.hand:
        p.hand.remove(card)
        game.lost_hand_card(p)
    old = p.equips.get(st)
    if old:
        game.discard.append(old)
        if old.name == 'baiyin':
            # Baiyin Shizi: losing this equipment heals 1 HP
            if p.alive:
                game.recover(p, 1)
    p.equips[st] = card


# ------------------------------------------------------------------
# delayed judgement (judge_delay)
# ------------------------------------------------------------------
def run_delay(game, card, p):
    if card not in p.judge_area:
        return
    p.judge_area.remove(card)
    name = card.name
    if name == 'lebu':
        # Lebusishu: a heart judgement succeeds (you may play), otherwise skip the play phase
        r = game.judge(p, judge_fn=lambda c: -1 if c.color == 'red' else 1)
        if r.get('bool') is False:
            p.skip_phase = 'phaseUse'
    elif name == 'shandian':
        # Shandian: spade 2-9 fails -> 3 thunder damage; otherwise move it to the next player
        r = game.judge(p, judge_fn=lambda c: -1 if (c.suit == 'spade' and 2 <= c.number <= 9) else 1)
        if r.get('bool') is False:
            game.damage(p, 3, source=None, nature='thunder', card=card)
        else:
            nxt = game.next_player(p)
            nxt.judge_area.insert(0, card)
    elif name == 'bingliang':
        # Bingliang Cunduan (extra.js L324): non-club judgement -> skip the draw phase
        r = game.judge(p, judge_fn=lambda c: 1 if c.suit == 'club' else -2)
        if r.get('bool') is False:
            p.skip_phase = 'phaseDraw'
    elif name == 'binglinchengxia':
        # Binglin Chengxia: non-diamond judgement -> discard all equipment or take 1 damage
        r = game.judge(p, judge_fn=lambda c: -1 if c.suit != 'diamond' else 1)
        if r.get('bool') is False:
            if game.choose_effect_option(p, 'binglinchengxia', ['discard_equip', 'damage']) == 'damage':
                game.damage(p, 1, source=None, card=card)
            else:
                for c in list(p.equips.values()):
                    game.discard.append(c)
                    game.lost_equip_card(p, c)
                p.equips = {}


# ------------------------------------------------------------------
# Catapult (toushiche_skill L2126-2146): in the end phase, each player holding more cards than you discards 1
# ------------------------------------------------------------------
def toushiche_effect(game, owner):
    if not owner.alive:
        return
    hc = owner.countCards('h')
    for p in game.alive_players():
        if p != owner and p.countCards('h') > hc and p.alive:
            c = game.choose_to_discard(p, 1, area='h', prompt='Catapult: discard a hand card')
            for x in c:
                if x in p.hand:
                    p.hand.remove(x)
                    game.discard.append(x)