# -*- coding: utf-8 -*-
"""修复 z 行残留的 /  / 双斜杠。"""
import sys

p = 'src/train/full_dqn.py'
src = open(p, encoding='utf-8').read()
bad = "z = (math.log(var) - math.log(fixed_stats['var'])) /  / math.sqrt(2.0 / (n - 1) + 2.0 / (fixed_stats['n'] - 1))"
good = "z = (math.log(var) - math.log(fixed_stats['var'])) / math.sqrt(2.0 / (n - 1) + 2.0 / (fixed_stats['n'] - 1))"
if bad not in src:
    print('BAD_ANCHOR_NOT_FOUND')
    sys.exit(1)
src = src.replace(bad, good, 1)
open(p, 'w', encoding='utf-8').write(src)
print('FIXED2_OK')