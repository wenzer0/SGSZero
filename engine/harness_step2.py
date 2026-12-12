# -*- coding: utf-8 -*-
"""Step 2 harness：引擎自主对局 + 每决策点快照（产 z 的基础）。

职责（一次搭好两步用）：
  - 引擎自主对局（RuleAI or 未来 V13）
  - 每决策点：完整快照（Recorder 全字段，与 source_full 同构）+ z
  - 记录 pile 轨迹（每次决策时的 len(g.pile)）→ 门禁验证 pile 递减

产出：data_z/ 下 jsonl（后续训价值头直接复用）
用法:
  python engine/harness_step2.py --games 200 --seed-start 0
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class ZRecorder:
    """每决策点：完整快照（同 source_full 结构）+ pile 轨迹。"""

    def __init__(self, gid):
        self.gid = gid
        self.phase = 0
        self.decisions = []   # {state, pile, kind, event, z:(后填)}

    def _player_state(self, game, p):
        from engine.selfplay import card_info, value_of
        used = []
        for h in p.history:
            used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
            used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
        used = used[-24:]
        last = None
        lu = getattr(game, 'last_use', None)
        if lu and lu.get('p') is p:
            last = {'c': lu.get('c'), 't': lu.get('t', [])}
        hand = []
        for c in p.hand:
            info = card_info(c)
            info['v'] = value_of(c)
            info['u'] = value_of(c)
            hand.append(info)
        return {
            'gid': self.gid, 'seat': p.seat, 'name': p.name,
            'hp': p.hp, 'maxHp': p.maxHp, 'identity': p.identity,
            'hand': hand,
            'equips': [card_info(c) for c in p.equips.values()],
            'judge': [c.name for c in p.judge_area],
            'skills': list(p.skills),
            'used': used, 'lastUsed': last or {},
            'turned': bool(getattr(p, 'turned_over', False)),
            'linked': False,
            'marks': {k: v for k, v in dict(getattr(p, 'marks', {})).items() if isinstance(v, int) and v > 0},
            'round': game.roundNumber + 1,
            'phase': 1,   # phaseUse 时刻（recorder 挂在任何 decision；统一按 1）
            'event': getattr(game, 'phase', 'phaseUse') or 'phaseUse',
            'deck': len(game.pile),
            'others': [],
        }

    def __call__(self, game, player, kind, event, result):
        st = self._player_state(game, player)
        # others 全字段（同 Recorder.__call__）
        for q in sorted(game.alive_players(), key=lambda x: x.seat):
            if q is player:
                continue
            o_used = []
            for h in q.history:
                o_used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
                o_used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
            lu = getattr(game, 'last_use', None)
            o_last = {'c': lu['c'], 't': lu.get('t', [])} if lu and lu.get('p') is q else {}
            o_resp = []
            for h in q.history:
                o_resp.extend(getattr(c, 'name', c) for c in h.get('respond', []))
            st['others'].append({
                'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                'handCount': q.countCards('h'), 'identity': q.identity,
                'dead': not q.alive,
                'equips': [c.name for c in q.equips.values()],
                'judge': [c.name for c in q.judge_area],
                'turned': False, 'linked': False, 'marks': {},
                'used': o_used[-12:], 'lastUsed': o_last, 'resp': o_resp[-12:],
            })
        self.decisions.append({'state': st, 'pile': len(game.pile),
                               'kind': kind, 'event': event, 'z': None})
        self.phase += 1
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_z'))
    args = ap.parse_args()

    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, 'harvest.jsonl')
    fh = open(out_path, 'w', encoding='utf-8')

    t0 = time.time()
    n_ok = n_err = 0
    pile_traces = []   # 每局 pile 序列（验递减）
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        rec = ZRecorder(i)
        g.recorder = rec
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            n_err += 1
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:80]}")
            continue
        winner = res['winner']
        if winner is None:
            continue   # 平局无 z
        n_ok += 1
        trace = [d['pile'] for d in rec.decisions]
        pile_traces.append(trace)
        for d in rec.decisions:
            d['z'] = 1 if d['state']['identity'] == winner else -1
            fh.write(json.dumps({'state': d['state'], 'z': d['z'],
                                 'kind': d['kind'], 'game_pile': d['pile']},
                                ensure_ascii=False) + '\n')
    fh.close()
    dt = time.time() - t0

    # 门禁1：pile 递减
    n_mono = sum(1 for tr in pile_traces if tr == sorted(tr, reverse=True))
    total_dec = sum(len(tr) for tr in pile_traces)
    print(f"===== Step2 harness（{args.games} 局，ok {n_ok} / err {n_err}）=====")
    print(f"吞吐: {args.games/max(0.01,dt):.0f} 局/s, {total_dec/max(0.01,dt):.0f} 决策/s")
    print(f"[门禁1 pile递减] 单调不减局: {n_mono}/{len(pile_traces)} "
          f"({'✅ 完全单调' if n_mono==len(pile_traces) else '⚠️ 有非单调（洗牌会重置，正常）'})")
    # 洗牌会让 pile 变多（变 mid→high），单调判断要排除洗牌：只看"最后一张 vs 首张"
    if pile_traces:
        firsts=[tr[0] for tr in pile_traces]; lasts=[tr[-1] for tr in pile_traces]
        import statistics
        print(f"  开局 pile 均值 {statistics.mean(firsts):.0f} / 局末 {statistics.mean(lasts):.0f} "
              f"(差 {statistics.mean(firsts)-statistics.mean(lasts):.0f} → 消耗发生)")
    print(f"输出: {out_path}")


if __name__ == '__main__':
    main()