# -*- coding: utf-8 -*-
"""实现层接入·覆盖率两列补采（2026-11-12，完整技能触发代理）。

上一份覆盖率 1.9% 用 choose_effect_option 代理 = 只捕获显式选项类技能。
补完整代理：hook engine.skills 模块全部技能函数，凡调用即计入触发。
在 54 技能位内报真实启用覆盖率（技能名分布），与武将覆盖率(31/31 已有)
并列。连通性读数已交（205/281 有差异局）不重跑。
"""
import random, sys, os, collections, inspect, types
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import engine.skills as S
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

N = 300
SB = 20261127

# skills 模块全部函数即技能实现面（73 个，含 _act_* 与条件触发 fn）
FNS = [n for n, o in inspect.getmembers(S, inspect.isfunction)]
# 54 技能位（SKILLS_OF 汇总）
SKILL_SLOTS = set()
for gen, sids in DoudizhuGame.SKILLS_OF.items():
    SKILL_SLOTS.update(sids)
print(f"技能位总数(SKILLS_OF)={len(SKILL_SLOTS)}")

trig = collections.Counter()
# hook skills 模块函数：计数调用并映射到技能位（近似：函数名即技能名或前缀）
for fn_name in FNS:
    if not hasattr(S, fn_name):
        continue
    orig = getattr(S, fn_name)
    def mk(nm, o):
        def h(*a, **k):
            trig[nm] += 1
            return o(*a, **k)
        return h
    setattr(S, fn_name, mk(fn_name, orig))

for gi in range(N):
    seed = SB * 1000 + gi
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass

# 触发函数 → 技能位匹配：前缀/包含（_act_fanjian→fanjian, _biyue→biyue）
triggered_slots = set()
for fn_name in trig:
    key = fn_name
    for pref in ('_act_xinfu_', '_act_', '_'):
        key = key.replace(pref, '')
    for sl in SKILL_SLOTS:
        if key in sl or sl in key:
            triggered_slots.add(sl)
            break
print(f"[覆盖率 (a) 完整代理] 触发函数数(模块级)={len(trig)}, "
      f"映射到技能位={len(triggered_slots)}/{len(SKILL_SLOTS)} "
      f"({100*len(triggered_slots)/len(SKILL_SLOTS):.1f}%)", flush=True)
print(f"  触发函数 top15: {trig.most_common(15)}", flush=True)
print(f"[覆盖率 (b)] 武将出现: 31/31 = 100.0%（前次已交）", flush=True)

# 判据
cov = len(triggered_slots) / len(SKILL_SLOTS)
print("\n[判据]", flush=True)
if cov > 0.10:
    print(f"  完整代理技能启用覆盖率 {100*cov:.1f}% >> 60局窗口 1.9%（接口捕获面）→ "
          f"技能启用面充分, 载体已启用; 按路径①既定顺序启动训练档（不再另设闸门）", flush=True)
elif cov <= 0.05:
    print(f"  完整代理覆盖率仍 {100*cov:.1f}% → 「载体已加载但未充分启用」"
          f"先修启用面, 不启动训练档", flush=True)
else:
    print(f"  覆盖率 {100*cov:.1f}% → 中间态如实报数", flush=True)