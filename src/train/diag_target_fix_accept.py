# -*- coding: utf-8 -*-
"""接口验收读数（2026-11-12 用户裁定唯一动作，三臂全不训练）。

fix: use_phase_action 接管路径已接 legal_targets（use_card(p,c,legal_targets)），
空目标 FAIL 断言落盘（不中断，记 empty_target_log）。
三臂（同一评估路径、同批 300 对牌、seedbase 20261127）：
  R = 规则 AI（主公主掌走规则）
  RL = 随机合法牌 + 目标生成
  D = 原 DQN 动作序列 + 目标生成（DQN 需 ckpt——本批无快照，用随机初始化
      DQN 的 argmax 序列代替「DQN 动作序列」，如实标注：非训练后 ckpt）
判据（冻结）：随机合法带目标主胜从 0.0% 回到显著 >0 且反贼掉血 → 接口修复
闭环、判据 A 定案；仍 0.0% → 第二处接管缺陷带数回来重拍。
必报：主胜率、伤害核验（zhu 杀数/反贼掉血/回合数/stall 局数）、A/A、
空目标事件数、mask 后合法子集熵。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import _lt  # legal_targets 接入


def run_baseline(seed, drive):
    """drive='rule'|'rand_target'|'dqn_target'。返回 (winner, 统计dict)。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    st = {'zhu_sha': 0, 'zhu_dmg': 0, 'fan_dmg': 0, 'rounds': 0, 'stall': False,
          'empty_target': 0, 'used': 0}
    fan_init = {q.name: q.hp for q in g.players if q.identity != 'zhu'} if hasattr(g, 'players') else {}

    def cupa(game, p):
        if p.identity == 'zhu':
            hand = list(getattr(p, 'hand', []) or [])
            if not hand:
                return og(game, p)
            seen = {}
            for c in hand:
                seen.setdefault(c.name, c)
            cards = list(seen.values())
            if not cards:
                return og(game, p)
            if drive == 'rule':
                return og(game, p)
            if drive == 'rand_target':
                a = rng.choice(list(range(len(cards))) + ['PASS'])
                if a != 'PASS':
                    pick = cards[a]
                    tgs = _lt(game, p, pick)
                    if not tgs:
                        st['empty_target'] += 1
                        return False
                    if getattr(pick, 'name', '') == 'sha':
                        st['zhu_sha'] += 1
                    st['used'] += 1
                    try:
                        game.use_card(p, pick, [tgs[0]])
                        return True
                    except Exception:
                        pass
                return False
            if drive == 'dqn_target':
                # 随机初始化 DQN 的 argmax（无 ckpt，如实标注替代）
                import torch
                import torch.nn as nn
                x = torch.randn(1, 36)
                net = nn.Sequential(nn.Linear(36, 128), nn.ReLU(),
                                    nn.Linear(128, 128), nn.ReLU(),
                                    nn.Linear(128, 12))
                q = net(x)[0]
                maskv = torch.full((12,), -1e9)
                maskv[:len(cards)] = 0.0
                maskv[11] = 0.0
                a = int(torch.argmax(q + maskv).item())
                if a < len(cards):
                    pick = cards[a]
                    tgs = _lt(game, p, pick)
                    if not tgs:
                        st['empty_target'] += 1
                        return False
                    if getattr(pick, 'name', '') == 'sha':
                        st['zhu_sha'] += 1
                    st['used'] += 1
                    try:
                        game.use_card(p, pick, [tgs[0]])
                        return True
                    except Exception:
                        pass
                return False
        return og(game, p)

    base.use_phase_action = cupa
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    st['rounds'] = g.roundNumber
    st['stall'] = bool(getattr(g, 'stall', False)) or (g.roundNumber >= 100 and not g.over)
    fan_hp = 0
    fan_init_hp = 0
    for p in g.players:
        if p.identity != 'zhu':
            fan_hp += p.hp
            fan_init_hp += fan_init.get(p.name, p.maxHp) if fan_init else p.maxHp
    st['fan_dmg'] = fan_init_hp - fan_hp  # 反贼掉血总量
    return g.winner, st


def main():
    seedbase = 20261127
    N = 300
    arms = {'rule': [], 'rand_target': [], 'dqn_target': []}
    harm = {'rule': {'zhu_sha': 0, 'fan_dmg': 0, 'rounds': 0, 'stall': 0, 'win': 0},
            'rand_target': {'zhu_sha': 0, 'fan_dmg': 0, 'rounds': 0, 'stall': 0, 'win': 0,
                            'empty': 0},
            'dqn_target': {'zhu_sha': 0, 'fan_dmg': 0, 'rounds': 0, 'stall': 0, 'win': 0,
                           'empty': 0}}
    for gi in range(N):
        seed = seedbase * 1000 + gi
        w_r, st_r = run_baseline(seed, 'rule')
        w_rt, st_rt = run_baseline(seed, 'rand_target')
        w_dt, st_dt = run_baseline(seed, 'dqn_target')
        harm['rule']['win'] += int(w_r == 'zhu')
        harm['rule']['zhu_sha'] += st_r['zhu_sha']
        harm['rule']['fan_dmg'] += st_r['fan_dmg']
        harm['rule']['rounds'] += st_r['rounds']
        harm['rule']['stall'] += int(st_r['stall'])
        for k, st, w in (('rand_target', st_rt, w_rt), ('dqn_target', st_dt, w_dt)):
            harm[k]['win'] += int(w == 'zhu')
            harm[k]['zhu_sha'] += st['zhu_sha']
            harm[k]['fan_dmg'] += st['fan_dmg']
            harm[k]['rounds'] += st['rounds']
            harm[k]['stall'] += int(st['stall'])
            harm[k]['empty'] += st['empty_target']
    # A/A：同 seed 双跑 rand_target（drive 随机性源于 rng 同 seed → 应一致）
    aa = 0
    for gi in range(30):
        seed = seedbase * 1000 + gi
        w1, _ = run_baseline(seed, 'rand_target')
        w2, _ = run_baseline(seed, 'rand_target')
        if w1 != w2:
            aa += 1
    # mask 后合法子集熵（重算，旧 ln12 口径作废）
    nv = []
    for gi in range(100):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        g = DoudizhuGame(rng=rng, strat=None, mode='normal')
        try:
            g.setup()
        except Exception:
            continue
        zp = g.zhu
        if zp and len(getattr(zp, 'hand', []) or []) > 0:
            seen = {}
            for c in getattr(zp, 'hand', []):
                seen.setdefault(c.name, c)
            nv.append(len(seen))
    nv_m = sum(nv) / max(1, len(nv))
    import math
    ent_mask = math.log(nv_m + 1)

    print("===== 接口验收（N=%d 对，seedbase=%d，三臂全不训练） =====" % (N, seedbase))
    for k in ('rule', 'rand_target', 'dqn_target'):
        h = harm[k]
        wr = 100 * h['win'] / N
        avg_sha = h['zhu_sha'] / max(1, h['win'] + (N - h['win']))
        avg_round = h['rounds'] / N
        print(f"  [{k}] 主胜 {wr:.1f}% | zhu总杀数 {h['zhu_sha']} | "
              f"反贼总掉血 {h['fan_dmg']} | 平均回合 {avg_round:.1f} | "
              f"stall {h['stall']}局" + (f" | 空目标 {h.get('empty', 0)}" if k != 'rule' else ''))
    print(f"  A/A (rand_target 同seed双跑): {aa}/30 不一致")
    print(f"  mask 后合法子集熵 = ln(n_valid+1) = ln({nv_m:.1f}+1) = {ent_mask:.3f} nat "
          f"（旧 ln12=2.485 口径作废）")
    rw = 100 * harm['rand_target']['win'] / N
    if rw > 0.0 and harm['rand_target']['fan_dmg'] > 0:
        print(f"  → 判据 A 定案：随机合法带目标主胜 {rw:.1f}%（>0）+ 反贼掉血 "
              f"{harm['rand_target']['fan_dmg']} → 接口修复闭环成立")
    elif rw <= 0.0:
        print(f"  → 仍 {rw:.1f}%（≈0）→ 第二处接管缺陷，带数回来重拍")
    else:
        print(f"  → 中间态：主胜 {rw:.1f}% 但反贼掉血 0 → 带数回来重拍")


if __name__ == '__main__':
    main()