# -*- coding: utf-8 -*-
"""tokenizer: encode_state_detailed（build/deploy 实际路径）的 others 循环加 LS: lastUsed。"""
import pathlib
import ast

P = pathlib.Path("src/tok/tokenizer.py")


def main():
    s = P.read_text(encoding="utf-8")

    # 在 detailed 路径的 others 循环里、identity 之后插 lastUsed 编码
    # 锚点：detailed 的 "if o.get(\"identity\"):" 后跟 ID: 输出
    old = '''            if o.get("identity"):
                out.append(self._id("ID:" + o["identity"]))
            if o.get("dead"):'''
    new = '''            if o.get("identity"):
                out.append(self._id("ID:" + o["identity"]))
            # \u6700\u8fd1\u4e00\u6b21\u52a8\u4f5c\uff08lastUsed\uff09\uff1a_wuxie \u573a\u666f=\u88ab\u65e0\u89e3\u7684\u9526\u56ca\uff08\u516c\u5f00\u53ef\u89c1\uff09
            _lu = o.get("lastUsed") or {}
            _lc = _lu.get("c")
            if _lc:
                _nm, _, _ = _card_parts(_lc)
                if _nm:
                    out.append(self._id("LS:" + _nm))
            if o.get("dead"):'''
    cnt = s.count(old)
    print(f"锚点出现 {cnt} 处（期望 1：encode_state_detailed）")
    assert cnt >= 1, "锚点缺失"
    s = s.replace(old, new, 1)

    P.write_text(s, encoding="utf-8")
    ast.parse(P.read_text(encoding="utf-8"))
    print("OK: detailed others 循环加 LS:lastUsed")


if __name__ == "__main__":
    main()