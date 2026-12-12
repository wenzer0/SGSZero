# -*- coding: utf-8 -*-
"""
engine/selfplay_taskd.py — 任务D（响应决策）数据生产

用途：引擎补任务D样本（真实 data 只有 ~5.2k chooseToRespond，不足）。
用引擎 normal 模式自对弈产数据，只保留响应决策类记录统计，验证可训练性。

输出：engine/output/taskd_N.jsonl（全量记录，供筛选用）；
另打印响应决策构成（杀→闪/南蛮/万箭/决斗/无懈/救人的条数与结构）。
"""
import os
import sys
import json
import time
import random
import collections

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.selfplay import Recorder


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    mode = sys.argv[2] if len(sys.argv) > 2 else 'normal'
    out_dir = os.path.join(ROOT, 'engine', 'output')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'taskd_{mode}_n{games}.jsonl')

    kinds = collections.Counter()
    respond_evt = collections.Counter()
    respond_ok = collections.Counter()
    respond_cards = collections.Counter()
    t0 = time.time()
    records = 0
    with open(out_path, 'w', encoding='utf-8') as fh:
        for i in range(games):
            rng = random.Random(10_000 + i)
            game = DoudizhuGame(rng=rng, strat=RuleAI(rng=rng), mode=mode)
            rec = Recorder(i, fh)
            game.recorder = rec
            game.run_full_game(max_rounds=100)
            records += rec.count

    # 统计（重读文件）
    with open(out_path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            kinds[r['kind']] += 1
            if r['kind'] == 'chooseToRespond':
                ev = r['state'].get('event', '')
                respond_evt[ev] += 1
                ok = (r.get('result') or {}).get('bool')
                respond_ok[str(ok)] += 1
                if ok and r['result'].get('cards'):
                    respond_cards[len(r['result']['cards'])] += 1

    dt = time.time() - t0
    print(f"===== 任务D数据生产 ({mode} {games}局) =====")
    print(f"总记录 {records} | 耗时 {dt:.1f}s ({records/dt:.0f}条/s)")
    print(f"kind 分布: {dict(kinds)}")
    print(f"\nchooseToRespond 事件分布:")
    for e, c in respond_evt.most_common():
        print(f"  {e}: {c}")
    print(f"\n响应 bool: {dict(respond_ok)} | 出牌条数(vs不出): {dict(respond_cards)}")
    print(f"\n输出: {out_path}")


if __name__ == '__main__':
    main()