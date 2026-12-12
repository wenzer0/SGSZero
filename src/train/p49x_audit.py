# -*- coding: utf-8 -*-
"""P49x：只读复算。① 复现 base/L1/L4 双 seed 胜率；② L4-vs-L1 直接配对；
③ L4 相对 base 的净收益是否真的来自「手少」次级键。"""
import os, sys, json, hashlib, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from p49_target import run_arm
from math import comb

def mcn(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2*sum(comb(n, i) for i in range(k+1))/(2**n))

def cmp(name, wa, wb, seed):
    n = len(wa)
    diffs = [u-v for u, v in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs)/n for _ in range(4000))
    c11 = sum(1 for u,v in zip(wa,wb) if u==1 and v==1)
    c10 = sum(1 for u,v in zip(wa,wb) if u==1 and v==0)
    c01 = sum(1 for u,v in zip(wa,wb) if u==0 and v==1)
    c00 = n-c11-c10-c01
    pt = 100.0*(sum(wa)-sum(wb))/n
    lo,hi = 100.0*bs[50], 100.0*bs[3950]
    p = mcn(c10, c01)
    print(f"[{name}] A={100*sum(wa)/n:.1f}% B={100*sum(wb)/n:.1f}% "
          f"Δ={pt:+.2f}pt CI[{lo:+.2f},{hi:+.2f}] 2×2({c11},{c10},{c01},{c00}) "
          f"McNemar p={p:.2e}", flush=True)
    return dict(name=name, a=100*sum(wa)/n, b=100*sum(wb)/n, pt=pt,
                lo=lo, hi=hi, cnt=[c11,c10,c01,c00], p=p)

out = []
for sdb, nm in ((20261127,'s1'), (20281127,'s2')):
    print(f"--- {nm} (sdb={sdb}) ---", flush=True)
    W = {}
    for m in ('base','L1','L4','L2'):
        w,_ = run_arm(sdb, m, n=1000)
        W[m] = w
        print(f"  [{nm} {m}] 胜率={100*sum(w)/len(w):.1f}%", flush=True)
    out.append(cmp(f'{nm} L1-vs-base', W['L1'], W['base'], 9100+sdb%97))
    out.append(cmp(f'{nm} L4-vs-base', W['L4'], W['base'], 9200+sdb%97))
    out.append(cmp(f'{nm} L4-vs-L1  ', W['L4'], W['L1'],   9300+sdb%97))
    out.append(cmp(f'{nm} L2-vs-base', W['L2'], W['base'], 9400+sdb%97))
json.dump(out, open('data_rl/p49x_audit.json','w'), ensure_ascii=False, indent=1)
print("[done] data_rl/p49x_audit.json")
