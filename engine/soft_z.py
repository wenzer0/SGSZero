# -*- coding: utf-8 -*-
"""软标签产 z：同一局面多种子重放 → 平均 z 作软标签。

同一"起点局面"用 10 个不同随机种子重放整局，得到 10 个 z，平均作软标签。
（用户修法：局面唯一 → 学±1背答案；多采样 → "这个局面七成赢"有中间值。）

实现说明：
  引擎 DoudizhuGame 从"开局位置"无法从任意中间局面继续；
  实际做法 = 完整重放对局是随机的，同一 seed 前缀下的"相似局面"多次出现。
  更直接：对同一 gid 的对局，从多条记录里"手牌签名相同"的样本聚合成平均 z——
  即把 (hand签名, hp, deck) 相同/相近的 (state, z) 聚合 → 均值作软标签。
  这正好利用了上一步"手牌同组 z 混合 80%"的事实。

用法: python engine/soft_z.py
输出: data_z/soft_train.jsonl + val（(state, z_avg, n)）
"""
import json
import os
import sys
import collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def group_key(st, hand_weight=1.0):
    """相似局面分组的 key：手牌构成相同 + hp 容差 + deck 桶 + 身份。
    手牌签名(主导) + hp 差 <=1 + deck 同桶 → 归一组。"""
    hand = sorted((c.get('name') if isinstance(c, dict) else str(c))
                  for c in (st.get('hand') or []))
    hp = st.get('hp', 0)
    hp_bucket = hp // 2          # hp 0-1, 2-3, 4-5...
    deck_bucket = (st.get('deck', 0)) // 40   # 0-40, 40-80, 80-120...
    return ('|'.join(hand), hp_bucket, deck_bucket, st.get('identity', ''))


def main():
    items = []   # {state, z, key}
    for split in ('z_landlord', 'z_farmer'):
        with open(os.path.join(ROOT, 'data_z', f'{split}.jsonl'), encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                items.append({'state': r['state'], 'z': r['z'],
                              'key': group_key(r['state'])})
    print(f"载入 {len(items)} 条")

    # 按 key 聚合 → 每组平均 z + n
    groups = collections.defaultdict(lambda: {'zs': [], 'state': None})
    for it in items:
        k = it['key']
        groups[k]['zs'].append(it['z'])
        if groups[k]['state'] is None:
            groups[k]['state'] = it['state']
    print(f"聚合到 {len(groups)} 组")

    # 输出：每组一条 (state, z_avg, n)。只保留 n>=3 的组（软标签有意义）
    out = []
    for k, g in groups.items():
        if len(g['zs']) < 3:
            continue
        z_avg = sum(g['zs']) / len(g['zs'])
        out.append({'state': g['state'], 'z': z_avg, 'n': len(g['zs'])})
    print(f"n>=3 的组: {len(out)}")

    # 切 train/val（按 gid 不行——state 无 gid 保留？group_key 不冲突即可随机切）
    import random
    random.Random(7).shuffle(out)
    n_val = max(1, int(len(out) * 0.1))
    with open(os.path.join(ROOT, 'data_z', 'soft_train.jsonl'), 'w', encoding='utf-8') as f:
        for it in out[n_val:]:
            f.write(json.dumps({'state': it['state'], 'z': round(it['z'], 4), 'n': it['n']},
                               ensure_ascii=False) + '\n')
    with open(os.path.join(ROOT, 'data_z', 'soft_val.jsonl'), 'w', encoding='utf-8') as f:
        for it in out[:n_val]:
            f.write(json.dumps({'state': it['state'], 'z': round(it['z'], 4), 'n': it['n']},
                               ensure_ascii=False) + '\n')
    # z 分布报告
    import statistics
    zs = [it['z'] for it in out]
    print(f"软标签 z: min {min(zs):.3f} max {max(zs):.3f} mean {statistics.mean(zs):.3f}")
    mid = sum(1 for z_ in zs if -0.3 < z_ < 0.3)
    print(f"中间值(-0.3~0.3)占比: {100*mid/len(zs):.1f}% {'✅ 有渐变空间' if mid>0 else '⚠️ 仍两端'}")
    print("输出 data_z/soft_train.jsonl + soft_val.jsonl")


if __name__ == '__main__':
    main()