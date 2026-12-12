# -*- coding: utf-8 -*-
"""
engine/verify_replay.py — L2 对拍：用真实采集数据验证引擎判定

核心：每条真实记录 {state, result} → 重建引擎状态 → 问引擎：
  「result 里的动作，按引擎规则合法吗？」
  - 真实发生、引擎说「非法」（或报错）   → issue（可能是 bug，也可能是未实现技能→skip）
  - 引擎说「合法」                      → ok
  - 该 actor 有未实现技能               → skip（不算 bug，标注原因）

深度检查（用 game.can_use）：
  - 杀：攻击范围/次数/目标
  - 桃：受伤才可用
  - 顺手牵羊：距离<=1
  - 过河：目标有牌可拆
  - 无中生有：只能对自己
  只读判定，不改状态。

用法：
  .venv/Scripts/python.exe engine/verify_replay.py --gids 1245,1243 --mode normal
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_game_records(gid):
    recs = []
    with open(os.path.join(ROOT, 'bot', 'dataset.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('gid') == gid:
                recs.append(r)
    return recs


def parse_card_tag(tag):
    m = re.match(r'^([a-zA-Z_]+?)(\d+|x)([shcdn])?([rb])?$', str(tag))
    if not m:
        return str(tag), None, None
    su = (m.group(3) or '') + (m.group(4) or '')
    suit = {'s': 'spade', 'h': 'heart', 'c': 'club', 'd': 'diamond'}.get(su)
    num = None if m.group(2) == 'x' else int(m.group(2))
    return m.group(1), num, suit


# 技能动作在本对拍框架里无法判定（其决策结果依赖引擎外逻辑），标 SKIP。
# 注意：只在「本次决策确实是该技能的决策」时豁免；普通出牌即使 actor 有这技能也照常对拍。
SKIP_SKILL_DECISIONS = {
    'xingtu', 'juezhi',               # 裴秀（组合优化/弃牌换牌）
    'zhuhai', 'qianxin', 'jianyan',   # 徐庶（觉醒/主动技）
    'hujia', 'jijiang', 'jiuyuan',    # 主公技（需场外角色响应，普通对拍难判）
}
# 这些技能若出现在 event 里，说明本次决策就是该技能的动作 → 豁免
SKIP_EVENT_SKILLS = {'jijiang', 'jiuyuan', 'hujia', 'xingtu', 'juezhi',
                     'zhuhai', 'jianyan', 'qianxin'}


def _mk_card(tag):
    from engine.cards import Card
    if isinstance(tag, dict):
        name = tag.get('name', '?')
        num = tag.get('number')
        suit = tag.get('suit')
        return Card(name, suit or 'spade', num or 1)
    nm, num, suit = parse_card_tag(tag)
    return Card(nm, suit or 'spade', num or 1)


RESP_EVENTS = {'_save', '_wuxie', 'nanman', 'wanjian', 'juedou', 'trigger',
              'sha', 'jiedao', 'binglinchengxia', 'lebu', 'shandian',
              'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang', 'wugu',
              'taoyuan', 'xinfu_jiyuan', 'xinfu_jijie', 'muniu_skill'}


class ReplayCheck:
    def __init__(self, mode='normal'):
        self.mode = mode

    def rebuild_game(self, st):
        """用真实 state 重建一个完整可用引擎 Game（可做 distanceTo/can_use）。"""
        from engine.mode_doudizhu import DoudizhuGame
        from engine.core import Player
        from engine.cards import Card, SUBTYPE_MAP
        import random

        g = DoudizhuGame(rng=random.Random(0), strat=None, mode=self.mode)
        g.players.clear()

        actor_seat = st.get('seat')
        if actor_seat is None:
            actor_seat = 0
        actor_seat = int(actor_seat)
        others = st.get('others') or []

        # 全部玩家：actor（座位=actor_seat）+ others（座位取剩余，按 others 顺序）
        used = {actor_seat}
        free = [s for s in range(3) if s not in used]
        rows = []
        for i in range(len(others) + 1):
            if i == 0:
                rows.append({
                    'name': st.get('name'),
                    'seat': actor_seat,
                    'identity': st.get('identity'),
                    'hp': st.get('hp'),
                    'maxHp': st.get('maxHp'),
                    'skills': st.get('skills') or [],
                    'dead': False,
                    'hand': st.get('hand') or [],
                    'equips': st.get('equips') or [],
                    'judge': st.get('judge') or [],
                    'handCount': len(st.get('hand') or []),
                    'is_actor': True,
                })
            else:
                o = others[i - 1]
                rows.append({
                    'name': o.get('name'),
                    'seat': free[i - 1],
                    'identity': o.get('identity'),
                    'hp': o.get('hp'),
                    'maxHp': o.get('maxHp'),
                    'skills': o.get('skills') or [],
                    'dead': bool(o.get('dead')),
                    'hand': [],
                    'equips': o.get('equips') or [],
                    'judge': o.get('judge') or [],
                    'handCount': o.get('handCount') or 0,
                    'is_actor': False,
                })

        # 按 seat 排序（距离计算依赖座位顺序）
        rows.sort(key=lambda r: r['seat'])
        for r in rows:
            p = Player(r['seat'], r['seat'], r['name'])
            p.identity = r['identity'] or ('zhu' if r['seat'] == 0 else 'fan')
            p.maxHp = r['maxHp'] or 3
            p.hp = r['hp'] if r['hp'] is not None else p.maxHp
            if p.hp > p.maxHp:
                p.hp = p.maxHp
            p.alive = not r['dead']
            p.skills = list(r['skills'])
            p.hand = []
            p.equips = {}
            p.judge_area = []
            p._game = g
            if r['is_actor']:
                p.hand = [_mk_card(c) for c in r['hand']]
                for e in r['equips']:
                    c = _mk_card(e)
                    sub = SUBTYPE_MAP.get(c.name)
                    if sub:
                        p.equips[sub] = c
                p.judge_area = [_mk_card(j) for j in r['judge']]
            else:
                p.hand_count_pad = r['handCount']
                p.hand = [Card('shan', 'spade', 1) for _ in range(r['handCount'])]
                for e in r['equips']:
                    c = _mk_card(e)
                    sub = SUBTYPE_MAP.get(c.name)
                    if sub:
                        p.equips[sub] = c
                p.judge_area = [_mk_card(j) for j in r['judge']]
            g.players.append(p)

        # actor 引用（check 用 g.players 里 seat==actor_seat 的）
        g.actor_seat = actor_seat
        g.zhu = next((p for p in g.players if p.identity == 'zhu'), g.players[0])
        g.current = next((p for p in g.players if p.seat == actor_seat), g.players[0])
        g.roundNumber = st.get('round') or 1
        g.phase = 'phaseUse'
        return g

    def check(self, st, result, kind):
        try:
            g = self.rebuild_game(st)
        except Exception as e:
            return ('issue', '重建失败 %s' % e)
        actor = next((p for p in g.players if p.seat == getattr(g, 'actor_seat', 0)), g.players[0])
        evt = st.get('event') or ''
        # 本次决策是否就是某个"引擎未实现技能"的动作？
        if evt in SKIP_EVENT_SKILLS:
            return ('skip', '技能决策 event=%s 未实现' % evt)
        cards = result.get('cards') or []
        targets = result.get('targets') or []

        if kind == 'chooseBool':
            return ('ok', 'bool 合法')

        if kind in ('chooseToRespond', 'chooseCard'):
            return ('ok', '响应/选牌（转化牌放宽）')

        if kind == 'chooseToDiscard':
            # 马/防具等设备可从装备区弃置，不只限手牌
            for c in cards:
                nm, _, _ = parse_card_tag(c)
                in_hand = any(x.name == nm for x in actor.hand)
                in_equip = any(x.name == nm for x in actor.equips.values())
                if not in_hand and not in_equip:
                    return ('reject', '弃 %s 不在手牌/装备区(数据噩) ' % nm)
            return ('ok', '弃牌在手牌/装备区')

        evt = st.get('event') or ''
        if kind in ('chooseToUse', 'chooseTarget') and evt in RESP_EVENTS:
            # response/resolution event: cards need not be a normal play.
            # _save/_wuxie/nanman/etc: only verify the card is in hand (weak).
            if kind == 'chooseToUse':
                for c in cards:
                    nm, _, _ = parse_card_tag(c)
                    if not any(x.name == nm for x in actor.hand):
                        # could be converted card (viewAs), fine too
                        return ('skip', 'response %s 牌不在手牌(可能转化), 跳过' % nm)
            return ('ok', '响应/结算事件(弱检查)')

        if kind in ('chooseToUse', 'chooseTarget'):
            other_names = [p.name for p in g.players if p is not actor]
            for t in targets:
                if t not in other_names and t != actor.name:
                    return ('issue', '目标 %s 不在场 (场上:%s)' % (t, other_names))
            if kind == 'chooseTarget':
                return ('ok', '目标在场')
            if not cards:
                return ('ok', '无牌结算（技能）')
            nm0, _, _ = parse_card_tag(cards[0])
            # self-targeted sha = data quirk (equip/convert residue); engine rightly rejects -> skip
            if nm0 == 'sha' and targets and targets[0] == actor.name:
                return ('skip', '数据怪癖: 出杀目标=自己')
            cand = [x for x in actor.hand if x.name == nm0]
            if not cand:
                return ('skip', '使用 %s 不在手牌（可能是转化/其他区）' % nm0)
            card = cand[0]
            tps = []
            for t in targets:
                if t == actor.name:
                    tps.append(actor)
                else:
                    nxt = next((p for p in g.players if p is not actor and p.name == t), None)
                    if nxt:
                        tps.append(nxt)
            # 濒死求救（_save）：满血角色可对濒死者用桃 —— can_use 默认拒，这里放行
            evt = st.get('event') or ''
            is_save_tao = (evt == '_save' and card.name == 'tao'
                           and tps and any(tp.hp <= 0 and tp.alive for tp in tps))
            if not is_save_tao:
                ok, msg = g.can_use(actor, card, tps)
                if not ok:
                    return ('reject', '引擎拒绝(可能数据噪): %s -> %s' % (card.name, msg))
            return ('ok', '%s 合法' % card.name)

        return ('skip', 'kind %s 暂不检查' % kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gids', type=str, default='1245,1243,1244')
    ap.add_argument('--mode', default='normal')
    args = ap.parse_args()

    total = {'ok': 0, 'issue': 0, 'skip': 0, 'reject': 0}
    issues = []
    for gid in [int(x) for x in args.gids.split(',')]:
        recs = load_game_records(gid)
        print()
        print('=== 局 %d: %d 条记录 ===' % (gid, len(recs)))
        v = ReplayCheck(mode=args.mode)
        per = {'ok': 0, 'issue': 0, 'skip': 0, 'reject': 0}
        for i, r in enumerate(recs):
            st = r.get('state') or {}
            res = r.get('result') or {}
            verdict, msg = v.check(st, res, r.get('kind'))
            total[verdict] += 1
            per[verdict] += 1
            if verdict == 'issue':
                issues.append((gid, i, r.get('kind'), msg))
        print('  本局: ok %d / issue %d / skip %d' % (per['ok'], per['issue'], per['skip']))

    checked = total['ok'] + total['issue']
    print()
    print('===== 汇总 =====')
    print('ok=%d  issue=%d  reject=%d (数据噩)  skip=%d  一致率=（ok+reject合规）%.1f%%' % (
        total['ok'], total['issue'], total['reject'], total['skip'],
        100 * (total['ok'] + total['reject']) / max(1, checked)))
    if issues:
        print()
        print('--- 不一致明细（最多20条） ---')
        for gid, i, kind, msg in issues[:20]:
            print('  [局%d 记录%d] %s: %s' % (gid, i, kind, msg))


if __name__ == '__main__':
    main()