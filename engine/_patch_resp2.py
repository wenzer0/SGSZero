# -*- coding: utf-8 -*-
"""ASCII-safe patch: define RESP_EVENTS at module level."""
import pathlib
import ast

P = pathlib.Path("engine/verify_replay.py")


def main():
    s = P.read_text(encoding="utf-8")

    # add RESP_EVENTS constant right before the ReplayCheck class
    anchor = "class ReplayCheck:\n"
    const = """RESP_EVENTS = {'_save', '_wuxie', 'nanman', 'wanjian', 'juedou', 'trigger',
              'sha', 'jiedao', 'binglinchengxia', 'lebu', 'shandian',
              'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang', 'wugu',
              'taoyuan', 'xinfu_jiyuan', 'xinfu_jijie', 'muniu_skill'}


class ReplayCheck:
"""
    assert anchor in s, "class anchor"
    s = s.replace(anchor, const, 1)
    P.write_text(s, encoding="utf-8")
    ast.parse(P.read_text(encoding="utf-8"))
    print("PATCH OK: RESP_EVENTS defined at module level")


if __name__ == "__main__":
    main()