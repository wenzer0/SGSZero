# -*- coding: utf-8 -*-
"""Fix validation loop unpacking for dual-net (4-tuple forward)."""
import pathlib
import ast

P = pathlib.Path("src/train/train.py")


def main():
    s = P.read_text(encoding="utf-8")

    old = """                if use_value:
                    logits, _, _ = model(b["tokens"], b["mask"], b["self_pos"],
                                         b["hand_pos"])
                else:
                    logits = model(b["tokens"], b["mask"], b["self_pos"])"""
    new = """                _out = model(b["tokens"], b["mask"], b["self_pos"],
                              b["hand_pos"] if (use_value or use_sv) else None)
                if isinstance(_out, tuple):
                    logits = _out[0]          # (logits,) / (logits,sv) / (logits,vlogits,vmask[,sv])
                else:
                    logits = _out"""
    assert old in s, "val forward"
    s = s.replace(old, new, 1)

    P.write_text(s, encoding="utf-8")
    ast.parse(P.read_text(encoding="utf-8"))
    print("OK train.py: validation loop handles 3/4-tuple forward")


if __name__ == "__main__":
    main()