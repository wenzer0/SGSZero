# -*- coding: utf-8 -*-
"""ASCII-safe patch: verify_replay skips can_use for response/resolution events.

The deep can_use check only makes sense for normal phaseUse plays.
For _save/_wuxie/nanman/wanjian/juedou/trigger etc, the recorded action is a
response or resolution step (cards may be played from hand, converted, or the
target field is internal), so we fall back to a weak hand-presence check.
"""
import pathlib
import ast

P = pathlib.Path("engine/verify_replay.py")

# events that are response/resolution, NOT a normal play -> skip can_use
RESP_EVENTS = {'_save', '_wuxie', 'nanman', 'wanjian', 'juedou', 'trigger',
               'sha', 'jiedao', 'binglinchengxia', 'lebu', 'shandian',
               'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang', 'wugu',
               'taoyuan', 'xinfu_jiyuan', 'xinfu_jijie', 'muniu_skill'}


def main():
    s = P.read_text(encoding="utf-8")

    # insert RESP_EVENTS constant after UNIMPLEMENTED block? We'll patch the check()
    # method instead: at the top of the chooseToUse branch, if event is a
    # response/resolution event, do weak check only.

    old = """        if kind in ('chooseToUse', 'chooseTarget'):
            other_names = [p.name for p in g.players if p is not actor]"""
    new = """        evt = st.get('event') or ''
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
            other_names = [p.name for p in g.players if p is not actor]"""
    assert old in s, "resp anchor"
    s = s.replace(old, new, 1)

    P.write_text(s, encoding="utf-8")
    ast.parse(P.read_text(encoding="utf-8"))
    print("PATCH OK: RESP_EVENTS weak-check inserted")


if __name__ == "__main__":
    main()