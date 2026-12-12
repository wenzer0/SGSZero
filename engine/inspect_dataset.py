# -*- coding: utf-8 -*-
"""
engine/inspect_dataset.py — 只读分析 bot/dataset.jsonl 的 schema（对拍/产数据用）。
不写任何采集文件。运行：
  .venv/Scripts/python.exe engine/inspect_dataset.py
"""
import json, sys, collections, os

path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bot', 'dataset.jsonl')

kinds = collections.Counter()
state_keys = collections.Counter()
result_keys = collections.Counter()
gids = set()
rounds = [0, 0]          # min,max
phases = [10 ** 9, 0]
hand_shape = collections.Counter()
others_keys = collections.Counter()
n = 0
sample_by_kind = {}

with open(path, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        n += 1
        kind = rec.get('kind')
        kinds[kind] += 1
        st = rec.get('state') or {}
        state_keys[tuple(sorted(st.keys()))] += 1
        others_keys[tuple(sorted((st.get('others') or [{}])[0].keys())) if st.get('others') else ('none',)] += 1
        res = rec.get('result') or {}
        result_keys[tuple(sorted(res.keys()))] += 1
        gid = rec.get('gid')
        if gid is not None:
            gids.add(gid)
        r = st.get('round')
        if isinstance(r, int):
            rounds[0] = min(rounds[0], r); rounds[1] = max(rounds[1], r)
        ph = st.get('phase')
        if isinstance(ph, int):
            phases[0] = min(phases[0], ph); phases[1] = max(phases[1], ph)
        h = st.get('hand') or []
        hand_shape[len(h)] += 1
        if kind in ('chooseToUse', 'chooseBool', 'chooseToDiscard', 'chooseTarget', 'chooseToRespond', 'chooseControl') and kind not in sample_by_kind:
            sample_by_kind[kind] = rec

print(f'总记录数: {n}')
print(f'局数(gid): {len(gids)}')
print(f'round 范围: {rounds}')
print(f'phase 范围: {phases}')
print()
print('--- kind 分布 ---')
for k, c in kinds.most_common():
    print(f'  {k}: {c} ({100*c/n:.1f}%)')
print()
print('--- state keys ---')
for k, c in state_keys.most_common(8):
    print(f'  {k}: {c}')
print()
print('--- others keys ---')
for k, c in others_keys.most_common(5):
    print(f'  {k}: {c}')
print()
print('--- result keys ---')
for k, c in result_keys.most_common(10):
    print(f'  {k}: {c}')
print()
print('--- 手牌张数分布 top8 ---')
for k, c in hand_shape.most_common(8):
    print(f'  {k}: {c}')
print()
for kind in ('chooseToUse', 'chooseBool', 'chooseToDiscard', 'chooseTarget', 'chooseToRespond', 'chooseControl', 'chooseCard', 'chooseButton', 'chooseCardTarget'):
    if kind in sample_by_kind:
        print(f'--- {kind} 样例 ---')
        print(json.dumps(sample_by_kind[kind], ensure_ascii=False)[:800])
        print()