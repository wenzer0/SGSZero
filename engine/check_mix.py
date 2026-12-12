# -*- coding: utf-8 -*-
"""相似局面 z 混合度检查（用户定法）。

取 100 个锚点局面 → 找 token 序列编辑距离最近 5 个 → 看 z 是否混着：
  混着(3赢2输) → 有中间值空间，软标签可行
  全一致     → "这个局面就是赢"，学±1对，问题在别处

辅助（手牌签名组）：hand 相同的组里 z 是否混合。
"""
import json
import sys
import random
import collections

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def _sig(st):
    """简化签名：手牌名排序 + hp + deck/10 + 身份（编辑距离基于此）。"""
    hand = sorted((c.get('name') if isinstance(c, dict) else str(c))
                  for c in (st.get('hand') or []))
    return '|'.join(hand) + f"|hp{st.get('hp', 0)}|dk{st.get('deck', 0)//10}|{st.get('identity', '')}"


def lev(a, b):
    if abs(len(a) - len(b)) > 60:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    sigs = []
    for split in ('z_landlord', 'z_farmer'):
        with open(f'data_z/{split}.jsonl', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                sigs.append((_sig(r['state']), r['z']))
    print(f"样本 {len(sigs)} | 唯一签名 {len(set(s for s, _ in sigs))}")

    # 辅助：手牌签名相同的组，z 是否混合
    by_hand = collections.defaultdict(list)
    for s, z in sigs:
        by_hand[s.split('|hp')[0]].append(z)
    multi = [(k, vs) for k, vs in by_hand.items() if len(vs) >= 2]
    mix = [vs for k, vs in multi if len(set(vs)) > 1]
    if multi:
        mixc = sum(len(vs) for vs in mix)
        tot = sum(len(vs) for vs in multi)
        print(f"[手牌同] 组 {len(multi)} | z混合组 {len(mix)} | 混合样本占比 {100*mixc/tot:.0f}%")

    # 主法：100 锚点 × 5 近邻（编辑距离）
    anchor_idx = random.Random(7).sample(range(len(sigs)), min(100, len(sigs)))
    near_tot = near_mix = 0
    for ai in anchor_idx:
        a, za = sigs[ai]
        cands = [(lev(a, b), z) for b, z in sigs if b != a]
        cands.sort()
        ds, zs = zip(*cands[:5])
        if min(ds) <= len(a) * 0.5:  # 近邻距离不超过签名一半
            near_tot += 1
            if len(set(zs)) > 1:
                near_mix += 1
    print(f"[编辑距离] 有近邻锚点 {near_tot}/100 | z混合 {near_mix} "
          f"→ {'✅ 有软标签空间，方案A可行' if near_mix > 0 else '❌ 全一致 = 学±1对，问题在别处'}")

    # 混合度细节：混合的近邻里 z 占比（是否 ~50/50）
    if near_mix:
        detail = []
        for ai in anchor_idx[:30]:
            a, za = sigs[ai]
            cands = sorted((lev(a, b), z) for b, z in sigs if b != a)[:5]
            zs = [z for _, z in cands]
            if len(set(zs)) > 1:
                detail.append(zs)
        print(f"混合样例: {detail[:5]}")


if __name__ == '__main__':
    main()