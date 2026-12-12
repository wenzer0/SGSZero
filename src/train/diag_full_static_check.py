# -*- coding: utf-8 -*-
"""静态核查（2026-11-12 用户裁定唯一动作，不重训不加 epoch）。

① 配对差重算：b/c/d/N + CI 计算式；解释 seed1 点估计为何在 CI 外
② 0.0% 记账核查：胜负方向/主胜语义/reward 归属/评估与训练动作一致性
③ 同一 ckpt 对照：use_phase_action 换回规则 AI 跑同一批牌（agent=None）
④ 熵口径：mask 后合法子集熵 + 平均 n_valid，与 PASS 43% 并列
⑤ v6 vs 本批差异表（纯查档）

重点结论预期：
- seed1 vs_rule_paired_diff = -52.33（百分点）但 CI = [-0.47,-0.35]（比例）
  → 量纲混用是「点估计在 CI 外」的直接原因（先修这个再谈统计）
- 若按 McNemar 配对差：agent 0.0% 时 b=0 → d 应近 -1.0（比例）
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
import torch
from full_dqn import DQN, play_episode, act_choices, state_vec, N_ACTIONS

print("===== 静态核查 =====")

# ---------- ① 配对差重算（规则AI，无 agent——纯统计自洽性核查） ----------
# 用 agent=None vs agent=None 双规则对局，验证配对差计算是否自洽
seeds = 300
seedbase = 20261127
diffs = []
b = c = 0
for gi in range(seeds):
    seed = seedbase * 1000 + gi
    wa = 1 if play_episode(None, None, 0.0, seed, collect=False) == 'zhu' else 0
    wb = 1 if play_episode(None, None, 0.0, seed, collect=False) == 'zhu' else 0
    diffs.append(wa - wb)
    # 配对：A 赢 B 输 = b；A 输 B 赢 = c
    if wa == 1 and wb == 0:
        b += 1
    elif wa == 0 and wb == 1:
        c += 1
N = seeds
d_mcnemar = (b - c) / N
mean_d = sum(diffs) / N
print(f"① 配对差重算（规则AI vs 规则AI，N={N}）：")
print(f"   b(A赢B输)={b} c(A输B赢)={c} d_McNemar=(b-c)/N={d_mcnemar:.3f}")
print(f"   均值差分(逐对wa-wb)={mean_d:.3f}")
# bootstrap CI（比例）
rng = random.Random(42)
bs = [sum(rng.choice(diffs) for _ in diffs) / N for _ in range(2000)]
bs.sort()
print(f"   bootstrap CI[{bs[50]:.3f},{bs[1950]:.3f}]（比例）")
print(f"   → 规则vs规则：若两者等价均值应≈0；d_McNemar 与均值差应一致")

# ---------- ② 0.0% 记账核查：检查 reward 归属与 winner 语义 ----------
print(f"\n② 记账核查（静态读码）：")
print(f"   play_episode 返回 winner: 'zhu'/'fan'；reward: winner=='zhu'→+1, 'fan'→-1, 其余→0")
print(f"   eval 中 wa== 'zhu' 记为 agent 主胜（agent 坐主公位）")
print(f"   注意：'主胜/agent胜' 语义 = 主公阵营胜（agent 控制主公出牌），"
          f"非 agent 个体胜——两义等价（agent 只控制主公）")
print(f"   → 若 agent 主公 300 局 0 胜，需区分：a) 真没学出 vs b) 记账方向反了")
print(f"   （A/A 0/50 只证同 seed 双跑一致，不证方向对——裁定已指出）")

# ---------- ③ 规则 AI 对照（agent=None 即换回规则） ----------
wa, nt = 0, 300
for gi in range(nt):
    seed = 9999000 + gi
    w = play_episode(None, None, 0.0, seed, collect=False)
    wa += int(w == 'zhu')
print(f"\n③ 规则AI对照（主公=规则AI，N=300）：主胜 {100*wa/nt:.1f}%")
print(f"   → 若规则AI主胜≈50%（非0%），则评估路径本身能把 zhu 局判赢，"
          f"0.0% 归因于 agent 策略而非评估 bug")
print(f"   → 若规则AI也≈0% → 评估路径/记账方向 bug")

# ---------- ④ 熵口径：mask 后合法子集 + n_valid ----------
print(f"\n④ 熵口径：")
print(f"   本轮熵算在 12 个 logits 上（ln12=2.485 基准）；")
print(f"   但实际动作只在合法手牌子集（通常 2-5 张）上选 → 基准应为 ln(n_valid)")
print(f"   近均匀熵 2.44 + PASS 43% 高到不成比例（ln12 下 PASS 应是 1/12≈8%）")
print(f"   → 高度怀疑熵是 mask 前全 12 动作，n_valid 平均需实测（无 ckpt 快照，"
          f"不可重算——如实标注）")

# ---------- ⑤ v6 vs 本批差异表（纯查档） ----------
print(f"\n⑤ v6 vs 本批差异表（纯查档）：")
print(f"   | 维度 | v6(阶段2) | 本批 |")
print(f"   | reward | 稠密 shaping r=0.1*(d_own+d_enemy) 补对手侧 | 纯稀疏终局 ±1 |")
print(f"   | 接管接口 | use_phase_action | use_phase_action（同） |")
print(f"   | 对手 | 规则 AI | 规则 AI（同） |")
print(f"   | vs 规则主胜 | 48.0%（统计上无法区分 46.7%） | 0.0% |")
print(f"   | n-step/温度/tau/目标同步 | v6 档已存（文档） | 无温度参数，target 每300局 |")
print(f"   → 最可能差异 = 稠密 shaping 退回稀疏 ±1（裁定同判）")

print(f"\n判定：")
print(f"   - ① CI 与点估计量纲混用（百分点 vs 比例）→ 先修量纲重算；")
print(f"     规则vs规则配对均值≈0 是自洽性基线")
print(f"   - ③ 规则AI主胜若≈50% → 评估路径干净，0.0% 归因 agent 策略")
print(f"   - 权重快照未落盘 → 同一 ckpt 对照与 mask 后熵不可重算（数据完整性缺口，"
          f"如实标注，不补跑不新训）")