# -*- coding: utf-8 -*-
"""M3 去饱和 v2 确定性校验：对比 run1/run2 两遍 jsonl，逐点数据须完全一致。

比较规则：
- meta 行：除 ts 外全部字段必须一致
- summary 行：必须一致
- rec 行：全部字段（含 cand_rolls 嵌套数组）逐行完全一致；json 序列化后逐行
  ==，任何差异即报行号与字段差异

用法: python src/train/diag_m3_desat_v2_cmp.py A.jsonl B.jsonl
"""
import json, sys

def load(path):
    meta, recs, summary = None, [], None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if 'meta' in obj:
                meta = obj['meta']
            elif 'summary' in obj:
                summary = obj['summary']
            else:
                recs.append(obj['rec'])
    return meta, recs, summary

def main():
    a, b = sys.argv[1], sys.argv[2]
    ma, ra, sa = load(a)
    mb, rb, sb = load(b)
    # meta 忽略 ts 与有意的遍标签（run、args.out——两遍唯一应不同的字段）
    def norm_meta(m):
        mm = dict(m)
        mm.pop('ts', None)
        mm.pop('run', None)
        if 'args' in mm and isinstance(mm['args'], dict):
            mm['args'] = dict(mm['args'])
            mm['args'].pop('out', None)
            mm['args'].pop('run', None)
        return mm
    meta_ok = norm_meta(ma) == norm_meta(mb)
    summary_ok = sa == sb
    n = min(len(ra), len(rb))
    recs_ok = True
    first_diff = None
    for i in range(n):
        if ra[i] != rb[i]:
            recs_ok = False
            if first_diff is None:
                first_diff = i
                for k in set(list(ra[i].keys()) + list(rb[i].keys())):
                    if ra[i].get(k) != rb[i].get(k):
                        first_diff = (i, k)
                        break
    print(f"fileA: {a}  meta={'OK' if meta_ok else 'DIFF'}  recs={len(ra)}  summary={'OK' if summary_ok else 'DIFF'}")
    print(f"fileB: {b}  meta={'OK' if meta_ok else 'DIFF'}  recs={len(rb)}  summary={'OK' if summary_ok else 'DIFF'}")
    print(f"rec 逐点完全一致: {'YES' if (recs_ok and len(ra) == len(rb)) else 'NO'}")
    if len(ra) != len(rb):
        print(f"  rec 行数不一致: A={len(ra)} B={len(rb)}")
    if not recs_ok:
        print(f"  首个不一致: 行 {first_diff[0] if isinstance(first_diff, tuple) else first_diff}, "
              f"字段 {first_diff[1] if isinstance(first_diff, tuple) else '?'}")
        for k in first_diff[1:2]:
            pass
    verdict = 'PASS' if (meta_ok and summary_ok and recs_ok and len(ra) == len(rb)) else 'FAIL'
    print(f"确定性校验: {verdict}")
    sys.exit(0 if verdict == 'PASS' else 1)

if __name__ == '__main__':
    main()