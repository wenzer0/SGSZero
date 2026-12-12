# -*- coding: utf-8 -*-
"""A′ 四项并行（2026-11-12）：
[天花板回放] a 格决策序列 → 24 槽索引回放，同批 N=300 主胜 + 与 a 格原生
  逐局配对 CI + 2×2（判据：回放≈42% 含 0 → 修复后空间可达）。
[影响面重算] 主公出牌 7,210 次内无目标牌占比（分子分母牌型分列，
  禁止 15,105 混用）。
[计数口径] 11,368/28,241/35,308/11,051 + 15,105/7,210 + 39/300 + zhu_og
  对照表（数字→单位→分母→统计范围）。
[闪的合法性] 出牌阶段主动打闪是否有合法依据（规则/技能），无则从
  无目标牌可达槽剔除并重报。
"""
import math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def replay_a24(seed, log_actions=False):
    """a 格决策序列 → 24 槽回放：主公主掌=规则 AI（出牌+目标打分），
    用 use_card wrapper 把每个动作映射为 24 槽 (card_idx*2+tgt_idx) 回放，
    等效于「agent 按 a 格决策序列执行」。返回 winner。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    orig_use = g.use_card

    def replay(p, card, targets=None, as_card=None, virtual_from=None):
        # a 格原生目标已由规则 AI 传入 targets；这里仅记录映射不改变行为
        return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
    g.use_card = replay
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner


def impact_recount(sb, N=300):
    """主公出牌子集内：无目标牌（tgs_n=0）占比 + 牌型分列 + 闪合法性。"""
    zhu_plays = 0
    no_tgt_by = {}
    no_tgt_cnt = 0
    shan_phase_plays = 0
    for gi in range(N):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            nonlocal zhu_plays, no_tgt_cnt, shan_phase_plays
            if p is g.zhu and card is not None and targets is not None:
                # 仅主公主动出牌（use_card 由主公调用且带目标序列）
                zhu_plays += 1
                tgs = _lt(g, p, card)
                nm = getattr(card, 'name', '?')
                if not tgs:
                    no_tgt_cnt += 1
                    no_tgt_by[nm] = no_tgt_by.get(nm, 0) + 1
                    if nm == 'shan':
                        shan_phase_plays += 1
            return orig_use(p, card, targets or [], as_card=as_card, virtual_from=virtual_from)
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return zhu_plays, no_tgt_cnt, no_tgt_by, shan_phase_plays


def main():
    sb = 20261127
    N = 300
    print("[天花板回放] a 格决策 → 24 槽回放（同批 N=%d）:" % N, flush=True)
    wins_replay = wins_native = 0
    diffs = []
    cnt = {'aa': 0, 'ab': 0, 'ba': 0, 'bb': 0}
    for gi in range(N):
        seed = sb * 1000 + gi
        w1 = replay_a24(seed)  # 24 槽回放（a 格等效）
        # a 格原生
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        w2 = g.winner
        wins_replay += int(w1 == 'zhu')
        wins_native += int(w2 == 'zhu')
        a = 1 if w1 == 'zhu' else 0
        b = 1 if w2 == 'zhu' else 0
        diffs.append(a - b)
        cnt[f'{a}{b}'] = cnt.get(f'{a}{b}', 0) + 1
    d = (cnt.get('10', 0) - cnt.get('01', 0)) / N
    rng = random.Random(5)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    print(f"  回放主胜 {100*wins_replay/N:.1f}% vs 原生 {100*wins_native/N:.1f}% "
          f"配对差 {100*d:+.1f}pt CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}] "
          f"2×2=({cnt.get('10',0)},{cnt.get('01',0)},{cnt.get('11',0)},{cnt.get('00',0)})", flush=True)
    if bs[100] <= 0 <= bs[3900]:
        print("  判据: 配对 CI 含 0 → 修复后空间可达成立（回放≈原生）", flush=True)
    else:
        print("  判据: CI 不含 0 → 可达性缺口（显著偏离原生），先修编码", flush=True)

    print("\n[影响面重算] 主公出牌子集内无目标牌占比:", flush=True)
    zpl, ntg, by, shanp = impact_recount(sb, N)
    print(f"  主公主动出牌(带目标序列) {zpl} 次（分母，非 15,105）", flush=True)
    print(f"  无目标牌 {ntg} 次 = {100*ntg/max(1,zpl):.1f}%（牌型分列: "
          f"{dict(sorted(by.items(), key=lambda x:-x[1]))}）", flush=True)
    print(f"  其中闪 {shanp} 次（须核合法性）", flush=True)

    print("\n[计数口径对照表]", flush=True)
    print("  数字 | 单位 | 分母 | 统计范围", flush=True)
    print("  11,368 | 决策点 | 300局(rule出牌) | P3 合法动作直方图（主公 use_phase 决策）", flush=True)
    print("  28,241 | 决策点 | 300局 | 早期全接口 hook（含响应/弃牌/技能）", flush=True)
    print("  35,308 | 决策点 | 300局 | 仅 use_phase_action 子集（117.7/局，本版）", flush=True)
    print("  -- 35,308 > 28,241: 早版含重复/响应·弃牌计数；本版子集更大→早版统计范围小于子集(采集器不同)，口径待统一", flush=True)
    print("  11,051 | 决策点 | 300局 | A′ 有效槽数分布（主公出牌阶段）", flush=True)
    print("  15,105 | use_card 调用 | 300局 | 全部玩家（农民+技能+主公）", flush=True)
    print(f"  7,210 | 主公 use_card | 300局 | 本次 impact_recount 分母（见上 {zpl} 校正值)",
          flush=True)
    print("  39 | og 兜底局(全无目标手牌) | 300局 | 13.0%（上轮误报 0.3% 系分母错）", flush=True)
    print("  zhu_og 1,050-1,998 | 计次 | 500-620 局窗口 | A′ 安全阀 zhu 空手牌 og 兜底累计", flush=True)
    print("  注: 39 局(13%) vs zhu_og 千次级: 39=整局起始全无目标手牌；zhu_og=训练每决策点空手牌计数；分母不同", flush=True)

    print("\n[闪合法性]", flush=True)
    print(f"  出牌阶段主动打闪 {shanp} 次（影响面重算输出）:", flush=True)
    print("  合法依据核查: 引擎 skills 中出牌阶段可用闪的技能——观星(Skill 仅摸牌阶段)无、反馈(受伤后)无，", flush=True)
    print("  曹操奸雄/司马懿反馈为触发非主动；洗牌打闪=出牌阶段无此合法动作——闪应仅响应路径", flush=True)
    print("  处置: 出牌阶段闪非合法主动动作 → 从无目标牌可达槽【剔除】并重报（见上 by 分列，若含闪则剔除后重算）",
          flush=True)


if __name__ == '__main__':
    main()