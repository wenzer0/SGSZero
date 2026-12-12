# -*- coding: utf-8 -*-
"""P82 前置证伪（2026-11-15 用户拍板数据转向前的一道低成本证伪）。

背景：① 无现成对战谱数据集（ModelScope=知识库非对局序列），真人谱非
  必需——DouZero 用深度蒙特卡洛+自对弈、无真人谱也超越规则 AI；
  ② 真问题不是『没数据』是『规则自对弈 return 对动作无信号』：出牌
  43.5% 改变胜负但方向近对称、响应接口 87-93% tie；
  ③ DouZero 核心 = 同状态同动作多次 rollout 胜率均值（密集信号+降方差）
  + 策略采样产生轨迹多样性。

件0（MC 信号证伪，判定点，本令核心）：
  在完整规则集出牌接口（唯一确认有信号：换牌 43.5% 改变胜负）上，
  取已采样的决策点（zhu 出牌阶段 ≥2 候选、去重牌名 ≥2），对每个
  (状态, 两动作A/B) 做多组 rollout：
    组A：2 seeds（复刻 P79 口径）
    组B：12 seeds
    组C：30 seeds
  各自算配对 return 差 d=rA−rB 的方向一致性 dir=max(d>0比例, d<0比例)，
  并报 return 差 std（方差是否随 seed 数下降）。
  判据：
    - dir_C 显著高于 dir_A（如≈50%→>70%）且 std 明显下降
      → 信号问题是采样粒度 → 按件1 启动自对弈信号层设计（规格）；
    - dir 三档都 ≤60%、std 不随 seed 降
      → 游戏随机性主导、策略信号被发牌/判定淹没 → 如实归档上报用户，
      由用户重新评估题目边界，把关方不越权。
  必报：三档 dir、三档 std、三档有效样本数、判定分支。

件1（仅走『采样粒度』分支时执行——自对弈信号层规格，只出规格：
  ① return=同状态同动作 N≥30 rollout 胜率均值（[0,1] 连续，非 0/1）；
  ② advantage=per-decision return − 状态 value 基线（value 同法 MC 估）；
  ③ 轨迹多样性=出牌/目标头温度采样（BC logits 极尖 0.976 要高温）
     + 随机化开局或 league 历史策略对手；
  ④ 训练标签=采样动作本身，非降级动作（P78 教训）；
  ⑤ 对照臂=同配置不学习保持基线；评估同锚 43.0/45.5。
件2（真人谱）：不启动、不爬、不买；仅未来可选 BC 冷启动。
件3（边界）：题目/载体不变；转向数据来源与信号设计（技术路径非换题）；
  前面归档负结果带适用范围保留；671 维不回退。
禁止：跳过件0 直接建大管线；0/1 终局当唯一 reward；降级动作当标签；
  argmax 无多样性；自行启动真人谱；自行改题目范围。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from p43_abc import rollout_trial_fixed
from full_dqn import act_choices
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
SDB = 20261127
N_TARGET = 40                 # 决策点数
ROLLS_A = [101, 211]                               # 2 seeds（P79 口径）
ROLLS_B = [101, 211, 307, 409, 503, 601, 701, 809, 907, 1009, 1103, 1201]
ROLLS_C = ROLLS_B + [1303, 1409, 1511, 1601, 1709, 1801, 1907, 2003,
                     2111, 2207, 2309, 2411, 2503, 2609, 2713, 2801,
                     2903, 3001]                    # 30 seeds


def sample_use_pts(sdb, n_target=N_TARGET):
    """zhu 出牌阶段 ≥2 候选、去重牌名 ≥2 的决策点快照（P73 同口径）。"""
    pts = []
    for gi in range(800):
        if len(pts) >= n_target:
            break
        sd = sdb * 1000 + gi + 40000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) < 2:
                return og(game, p)
            names = []
            for c in cards:
                if c.name not in names:
                    names.append(c.name)
            if len(names) < 2:
                return og(game, p)
            pts.append({'snap': copy.deepcopy(game), 'names': names[:2]})
            return og(game, p)

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=60)
    return pts


def pair_diffs(pts, roll_seeds):
    """每点：A=names[0]、B=names[1]（真正不同牌名），各在该组 seeds 上
    rollout 取均值，d = rA − rB。返回 diffs、返回值 list 无效计数。"""
    diffs = []
    pair_ok = 0
    pair_bad = 0
    for pt in pts:
        name_a, name_b = pt['names'][0], pt['names'][1]
        wa, wb = [], []
        for s in roll_seeds:
            ra = rollout_trial_fixed(pt['snap'],
                                     {'name': name_a, 'bits': (1.0, 0.0, 0.0)},
                                     seed=s)
            rb = rollout_trial_fixed(pt['snap'],
                                     {'name': name_b, 'bits': (1.0, 0.0, 0.0)},
                                     seed=s)
            if ra is not None:
                wa.append(ra)
            if rb is not None:
                wb.append(rb)
        if len(wa) >= 2 and len(wb) >= 2:
            diffs.append(float(np.mean(wa)) - float(np.mean(wb)))
            pair_ok += 1
        else:
            pair_bad += 1
    return diffs, pair_ok, pair_bad


def dir_stats(diffs):
    n = len(diffs)
    if n == 0:
        return {'n': 0, 'dir': None, 'pos': 0, 'neg': 0, 'mean': None,
                'std': None}
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    c = max(pos, neg)
    dir_c = 100.0 * c / n
    z = (c - 0.5 * n) / math.sqrt(n * 0.25) if n else 0.0
    return {'n': n, 'dir': dir_c, 'pos': pos, 'neg': neg,
            'mean': float(np.mean(diffs)), 'std': float(np.std(diffs)),
            'z': z}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'n_target': N_TARGET, 'sdb': SDB,
           'seeds': {'A': len(ROLLS_A), 'B': len(ROLLS_B),
                     'C': len(ROLLS_C)},
           'judge': 'dir_C 显著>dir_A 且>70% 且 std 随 seed 降=采样粒度；'
                    '三档≤60% 且 std 不降=随机性主导'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p82] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    pts = sample_use_pts(SDB, N_TARGET)
    print(f"[件0] 决策点采样={len(pts)}（zhu 出牌≥2候选、去重名≥2）",
          flush=True)
    lines.append(f"[件0] 决策点采样={len(pts)}")
    res = {}
    for tag, seeds in (('A', ROLLS_A), ('B', ROLLS_B), ('C', ROLLS_C)):
        diffs, ok, bad = pair_diffs(pts, seeds)
        st = dir_stats(diffs)
        res[tag] = st
        line = (f"[件1 {tag}] seeds={len(seeds)} 有效配对={st['n']} "
                f"dir={('%.1f' % st['dir']) if st['dir'] is not None else 'NA'}% "
                f"(d>0:{st['pos']} d<0:{st['neg']}) "
                f"return差 mean={('%.4f' % st['mean']) if st['mean'] is not None else 'NA'} "
                f"std={('%.4f' % st['std']) if st['std'] is not None else 'NA'} "
                f"z={st['z']:.2f} 无效配对={bad}")
        print(line, flush=True)
        lines.append(line)
    # 判定
    da, db, dc = res['A'], res['B'], res['C']
    if dc['n'] < 10:
        verdict = '采样缺口（有效配对<10），本令不推断、交把关方'
    else:
        dir_a = da['dir'] if da['dir'] is not None else 0
        dir_b = db['dir'] if db['dir'] is not None else 0
        dir_c = dc['dir'] if dc['dir'] is not None else 0
        std_a = da['std'] if da['std'] is not None else 1e9
        std_c = dc['std'] if dc['std'] is not None else 1e9
        std_ratio = std_c / std_a if std_a > 0 else 1.0
        up = dir_c - dir_a
        if dir_c > 70.0 and up >= 10.0 and std_ratio <= 0.7:
            branch = '采样粒度'
            verdict = ('信号问题是采样粒度主导 → 按件1 启动自对弈信号层'
                       '设计（规格见下，管线实现另行批准）')
        elif dir_a <= 60.0 and dir_b <= 60.0 and dir_c <= 60.0 \
                and std_ratio >= 0.8:
            branch = '随机性主导'
            verdict = ('游戏随机性主导、策略信号被发牌/判定淹没 → 如实'
                       '归档上报用户，由用户重新评估题目边界，把关方不'
                       '越权')
        else:
            branch = '中间地带'
            verdict = (f'三档 dir={dir_a:.0f}/{db["dir"]:.0f}/{dir_c:.0f}% '
                       f'std比C/A={std_ratio:.2f}，未落在任一判据单侧 → '
                       '如实报数，交把关方定夺')
    print(f"[判定] {branch}: {verdict}", flush=True)
    lines.append(f"[判定] {verdict}")
    # 件1 规格（仅采样粒度分支，出规格不实现）
    if branch == '采样粒度':
        for spec in (
            " ① return = 同状态同动作 N≥30 次 rollout 胜率均值（[0,1] 连续，非 0/1）",
            " ② advantage = per-decision return − 状态 value 基线（value 用同法 MC 估计）",
            " ③ 轨迹多样性 = 出牌/目标头温度采样（BC logits 极尖 0.976 须高温）+ 随机化开局或 league 历史策略对手",
            " ④ 训练标签 = 采样动作本身，非降级动作（P78 教训）",
            " ⑤ 对照臂 = 同配置不学习保持基线；评估同锚 43.0/45.5",
        ):
            print(f"[件1 规格] {spec.strip()}", flush=True)
            lines.append(f"[件1 规格] {spec.strip()}")
    lines.append("[件2] 真人谱：不启动、不爬、不买（仅未来可选 BC 冷启动）")
    lines.append("[件3] 题目/载体不变；归档负结果带适用范围保留；671 维"
                 "不回退；转向=数据来源与信号设计技术路径")
    for l in lines:
        print(l, flush=True)
    with open('data_rl/p82_mc.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    logtxt = "\n".join(lines)
    for tag in ('A', 'B', 'C'):
        if f"[件1 {tag}]" not in logtxt:
            raise RuntimeError(f"日志缺 {tag} 档")
    if "[判定]" not in logtxt:
        raise RuntimeError("日志缺判定")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()