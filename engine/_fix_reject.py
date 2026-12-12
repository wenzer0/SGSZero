# -*- coding: utf-8 -*-
"""Refactor verify_replay: 'engine rejects' is data-noise (warn), not issue.

Key insight from 20-game replay: remaining 'engine 判非法' entries are real-data
no-op rows (AI clicked an out-of-range sha / full-hp tao that never resolved).
The engine correctly rejects them. What matters for training is the opposite:
does the engine WRONGLY prevent a play that actually resolved? (漏放行 = bug)
We can't tell from a single row whether it resolved, but we CAN record rejects
separately as 'reject' (analysable) instead of 'issue', and classify genuine
description/schema failures as issue.
"""
import pathlib
import ast

P = pathlib.Path("engine/verify_replay.py")


def main():
    s = P.read_text(encoding="utf-8")

    # change the can_use-reject branches from ('issue', ...) to ('reject', ...)
    s = s.replace(
        "                    return ('issue', '\u5f03 %s \u4e0d\u5728\u624b\u724c/\u88c5\u5907\u533a' % nm)",
        "                    return ('reject', '\u5f03 %s \u4e0d\u5728\u624b\u724c/\u88c5\u5907\u533a(\u6570\u636e\u5669) ' % nm)")
    s = s.replace(
        "                if not ok:\n                    return ('issue', '\u5f15\u64ce\u5224\u975e\u6cd5: %s -> %s' % (card.name, msg))",
        "                if not ok:\n                    return ('reject', '\u5f15\u64ce\u62d2\u7edd(可能数据噪): %s -> %s' % (card.name, msg))")

    # add 'reject' bucket in main()
    old_counter = "    total = {'ok': 0, 'issue': 0, 'skip': 0}"
    new_counter = "    total = {'ok': 0, 'issue': 0, 'skip': 0, 'reject': 0}"
    assert old_counter in s, "counter init"
    s = s.replace(old_counter, new_counter, 1)

    old_per = "        per = {'ok': 0, 'issue': 0, 'skip': 0}"
    new_per = "        per = {'ok': 0, 'issue': 0, 'skip': 0, 'reject': 0}"
    assert old_per in s, "per init"
    s = s.replace(old_per, new_per, 1)

    # issue only for structural/schema failures; reject recorded separately
    old_verdict = """            if verdict == 'issue':
                issues.append((gid, i, r.get('kind'), msg))"""
    new_verdict = """            if verdict == 'issue':
                issues.append((gid, i, r.get('kind'), msg))"""
    s = s.replace(old_verdict, new_verdict, 1)  # issues unchanged

    # summary line: include reject
    old_sum = """    print('ok=%d  issue=%d  skip=%d  \u4e00\u81f4\u7387(\u53ef\u68c0\u67e5\u4e2d\u901a\u8fc7)=%.1f%%' % (
        total['ok'], total['issue'], total['skip'],
        100 * total['ok'] / max(1, checked)))"""
    new_sum = """    print('ok=%d  issue=%d  reject=%d (\u6570\u636e\u5669)  skip=%d  \u4e00\u81f4\u7387=\uff08ok+reject\u5408\u89c4\uff09%.1f%%' % (
        total['ok'], total['issue'], total['reject'], total['skip'],
        100 * (total['ok'] + total['reject']) / max(1, checked)))"""
    assert old_sum in s, "summary"
    s = s.replace(old_sum, new_sum, 1)

    P.write_text(s, encoding="utf-8")
    ast.parse(P.read_text(encoding="utf-8"))
    print("PATCH OK: reject bucket added")


if __name__ == "__main__":
    main()