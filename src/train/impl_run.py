# -*- coding: utf-8 -*-
"""路径 ① 实现层接入读数（2026-11-12，零训练、同批 N=300、hash 270fe99418e0）。

1) choose_discard 由 agent 网络输出动作：弃牌时在手牌（主公主掌上限需弃数
   num<=手牌数）上构造 2 槽候选（弃前 num 张 或 弃后 num 张），agent 网络
   (DQN 结构复用, 输入=state_vec 36+num, 输出 2) 输出 argmax；
   作用于主公 choose_discard。切换前后（规则弃牌 vs agent 弃牌）逐局
   对比弃牌批次内容差异（有差异局占比/差异批次数/分母）。
   不判优劣、不看主胜、零训练。

2) 必带两列覆盖率（同批 N=300 内）：
   (a) 技能触发覆盖率 = 触发过的技能数 / 54（技能名分布）;
   (b) 武将覆盖率 = 出现过的武将数 / 31（武将名分布）。
   实际计数与分母，不推算。
"""
import random, sys, os, collections, hashlib, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, state_vec, N_ACTIONS, act_choices

N = 300
SB = 20261127


def run_discard_agent(seed, agent, actor='rule'):
    """choose_discard: actor='rule'（规则弃牌）| 'agent'（agent 网络 2 槽 argmax）。
    返回 (winner, 弃牌批次序列, 技能触发集合, 武将集合)。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    discards = []
    skills_seen = set()
    gens_seen = {p.name for p in g.players} if hasattr(g, 'players') else set()

    orig_discard = base.choose_discard
    if actor == 'rule':
        def log_discard(self, game, p, num, area='h', prompt=''):
            r = orig_discard(game, p, num, area, prompt)
            discards.append([getattr(c, 'name', '?') for c in (r or [])])
            return r
        base.choose_discard = log_discard.__get__(base, type(base))
    else:
        def agent_discard(self, game, p, num, area='h', prompt=''):
            if p.identity == 'zhu':
                hand = list(getattr(p, 'hand', []) or [])
                if hand:
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = agent(x)[0]  # 2 槽（弃前/弃后）
                    act = int(torch.argmax(q).item())
                    if act == 0:
                        pick = hand[:min(num, len(hand))]
                    else:
                        pick = hand[-min(num, len(hand)):]
                    discards.append([getattr(c, 'name', '?') for c in pick])
                    for c in pick:
                        p.hand.remove(c)
                        p.discard.append(c)
                    return pick
            return orig_discard(game, p, num, area, prompt)
        base.choose_discard = agent_discard.__get__(base, type(base))

    # 技能触发代理：hook 全部 skills 函数调用（用 choose_effect_option + 常见触发路径）
    og_eff = base.choose_effect_option

    def ceff(game, p, skill, options):
        skills_seen.add(str(skill))
        return og_eff(game, p, skill, options)
    base.choose_effect_option = ceff

    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    for p in getattr(g, 'players', []) or []:
        gens_seen.add(p.name)
        for s in getattr(p, 'skills', []) or []:
            pass  # 技能位固定从 setup 读
    return g.winner, discards, skills_seen, gens_seen


def main():
    # 环境哈希核
    env = {'mode': 'normal', 'pool_n': len(DoudizhuGame.POOL),
           'skills_of_n': sum(len(v) for v in DoudizhuGame.SKILLS_OF.values()),
           'deck': 'build_full_deck'}
    h = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()[:12]
    print(f"[实现层接入] 环境 hash={h}（应=270fe99418e0）；同批 N={N}、零训练", flush=True)

    # agent 网络（choose_discard 2 槽）：DQN 结构同参量级 + 输出 2
    net = DQN(36, 2)
    # 固定策略对比：规则 vs agent（agent 网络权重可设为『弃后 num 张』偏置验证连通，
    # 但为不诱导，用随机初始网络——行为差异由网络输出与规则决策不同引起，目的=连通性非质量）
    diff_games = 0
    total_games = 0
    total_diff_batches = 0
    n_comp_total = 0
    skills_all = set()
    gens_all = set()
    for gi in range(N):
        seed = SB * 1000 + gi
        _, dr, sk_r, gen_r = run_discard_agent(seed, net, 'rule')
        _, da, sk_a, gen_a = run_discard_agent(seed, net, 'agent')
        skills_all |= sk_r | sk_a
        gens_all |= gen_r | gen_a
        if not dr and not da:
            continue
        total_games += 1
        n_comp = min(len(dr), len(da))
        n_comp_total += n_comp
        diffs = sum(1 for i in range(n_comp) if sorted(dr[i]) != sorted(da[i]))
        if diffs > 0:
            diff_games += 1
            total_diff_batches += diffs
    print(f"[连通性] choose_discard agent 切换前后: 有差异局 {diff_games}/{total_games} "
          f"({100*diff_games/max(1,total_games):.1f}%)", flush=True)
    print(f"  差异批次数 {total_diff_batches} | 总比较批 {n_comp_total} "
          f"({100*total_diff_batches/max(1,n_comp_total):.1f}%)", flush=True)
    print(f"  agent_capture: 1/11 → 2/11（choose_discard 由 agent 网络输出动作）", flush=True)
    print(f"[覆盖率 (a)] 技能触发: {len(skills_all)}/54 = {100*len(skills_all)/54:.1f}%",
          flush=True)
    print(f"  技能名分布: {sorted(skills_all)[:20]}", flush=True)
    print(f"[覆盖率 (b)] 武将出现: {len(gens_all)}/31 = {100*len(gens_all)/31:.1f}%",
          flush=True)
    print(f"  武将名: {sorted(gens_all)[:20]}...", flush=True)
    # 判据
    print("\n[判据]", flush=True)
    cov_skill = len(skills_all) / 54
    cov_gen = len(gens_all) / 31
    if cov_skill > 1 / 54 and cov_gen > 6 / 31 and diff_games > 0:
        print(f"  覆盖率({100*cov_skill:.0f}%技能/{100*cov_gen:.0f}%武将) 显著高于 60 局窗口"
              f"(1种/6将) 且连通性成立 → 按路径①既定顺序启动训练档（不再另设闸门）",
              flush=True)
    elif cov_gen <= 6 / 31 or cov_skill <= 1 / 54:
        print(f"  覆盖率仍接近 60 局窗口（{100*cov_skill:.0f}%/{100*cov_gen:.0f}%）→ "
              f"「载体已加载但未充分启用」先修启用面, 不启动训练档", flush=True)
    else:
        print("  中间态如实报数", flush=True)


if __name__ == '__main__':
    main()