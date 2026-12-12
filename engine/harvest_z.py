# -*- coding: utf-8 -*-
"""产 z harness（完整版）：HybridPlayer 身份分发 + ZRecorder 记录 (state, z)。

跑两种配置（--side landlord|farmer）：
  A: 地主 V13 vs 农民规则 → z=地主赢+1/-1（记录者=地主V13）
  B: 农民 V13 vs 地主规则 → z=农民方赢+1/-1（记录者=两个农民V13，各自视角）

输出 data_z/z_{side}.jsonl + 长度分布统计（观察3：对局轮数/牌堆分桶 vs bot）。

用法: python engine/harvest_z.py --games 200 --side landlord
      python engine/harvest_z.py --games 200 --side farmer
"""
import argparse
import json
import os
import random
import sys
import time
import collections

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class ZRecorder:
    """每决策点：完整快照（与 source_full 同构）+ z（按记录者身份回填）。"""

    def __init__(self, gid):
        self.gid = gid
        self.decisions = []  # {state, pile, identity}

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
            'phase': 1,
            'event': getattr(game, 'phase', 'phaseUse') or 'phaseUse',
            'deck': len(game.pile),
            'others': [],
        }

    def __call__(self, game, player, kind, event, result):
        st = self._player_state(game, player)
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
                               'identity': player.identity})
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--side', default='landlord', choices=['landlord', 'farmer'])
    args = ap.parse_args()

    from engine.v13_adapter import load_v13, HybridPlayer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.tok.tokenizer_v13 import _deck_bucket

    deploy, wuxie = load_v13()
    os.makedirs(os.path.join(ROOT, 'data_z'), exist_ok=True)
    out_path = os.path.join(ROOT, 'data_z', f'z_{args.side}.jsonl')
    fh = open(out_path, 'w', encoding='utf-8')

    t0 = time.time()
    n_ok = n_err = 0
    n_z_plus = n_z_minus = 0
    rounds_list = []
    deck_buckets = collections.Counter()
    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        zr = ZRecorder(i)
        g.recorder = zr
        vp = HybridPlayer(deploy, wuxie, base, rng, v13_side=args.side)
        g.strat = vp
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            n_err += 1
            print(f"[崩 seed{seed}] {type(e).__name__}: {str(e)[:80]}")
            continue
        winner = res['winner']
        if winner is None:
            continue
        n_ok += 1
        rounds_list.append(res['rounds'])
        # 只记录 V13 阵营的决策（z 按记录者身份）——农民配置记 2 人
        for d in zr.decisions:
            # 该记录者是否属于 V13 阵营
            is_v13 = (d['identity'] == 'zhu') == (args.side == 'landlord')
            if not is_v13:
                continue
            z = 1 if d['identity'] == winner else -1
            if z > 0:
                n_z_plus += 1
            else:
                n_z_minus += 1
            bucket = _deck_bucket(d['pile']) or '?'
            deck_buckets[bucket] += 1
            fh.write(json.dumps({'state': d['state'], 'z': z}, ensure_ascii=False) + '\n')
    fh.close()
    dt = time.time() - t0
    n_z = n_z_plus + n_z_minus

    bot_rounds = None
    print(f"===== 产z（{args.side}: {'地主V13' if args.side=='landlord' else '农民V13'}）=====")
    print(f"完成 {n_ok} 局 / 崩 {n_err} | 吞吐 {args.games/max(0.01,dt):.0f} 局/s")
    print(f"z 矛盾? +1 {n_z_plus} / -1 {n_z_minus} → 主要类 {100*max(n_z_plus,n_z_minus)/max(1,n_z):.0f}% "
          f"({'✅ 均衡' if max(n_z_plus,n_z_minus)<0.8*n_z else '⚠️ 失衡'})")
    if rounds_list:
        import statistics
        print(f"均轮 {statistics.mean(rounds_list):.1f} (min {min(rounds_list)} max {max(rounds_list)}) "
              f"| bot 约 13 轮 → 偏移 {100*(statistics.mean(rounds_list)-13)/13:+.0f}%")
    print(f"牌堆分桶: {dict(deck_buckets.most_common(6))}")
    print(f"输出: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == '__main__':
    main()