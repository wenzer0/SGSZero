# -*- coding: utf-8 -*-
"""修复 full_dqn.py 中 z 行的双反斜杠行继续语法错误（字面 `\\` + 换行）。"""
import sys

p = 'src/train/full_dqn.py'
src = open(p, encoding='utf-8').read()
lines = src.split('\n')
hit = False
for i, l in enumerate(lines):
    if l.strip().startswith('z = (math.log(var)'):
        stripped = l.rstrip().rstrip('\\')
        lines[i] = stripped + " / math.sqrt(2.0 / (n - 1) + 2.0 / (fixed_stats['n'] - 1))"
        if i + 1 < len(lines) and lines[i + 1].strip().startswith('math.sqrt'):
            lines[i + 1] = ''
        hit = True
        break
if not hit:
    print('ANCHOR NOT FOUND')
    sys.exit(1)
open(p, 'w', encoding='utf-8').write('\n'.join(lines))
print('FIXED_OK')