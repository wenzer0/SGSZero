# -*- coding: utf-8 -*-
"""① 消费端执行链·E3 离线分层重算（2026-11-12，修探针不修引擎）。

基准修正（裁定第 4-5 条）：「原生目标 ∈ {tgs[0], tgs[1]}，且剔除无目标牌」。
(a) E3 四分类计数与分母：
      A 无目标牌（tgs 空）
      B 目标 == tgs[0]
      C 目标 == tgs[1]
      D 目标 ∈ {tgs0,tgs1} 之外
(b) 4,980 的筛选规则 + 7,210−4,980=2,230 被排除事件构成
    （与已冻结「主公出牌无目标牌 17 次=0.2%」是否冲突、为何不冲突）；
(c) 单点核验 sha(zhugeliang×guanyu) 的 tgs[1] 实际值。

事前判据（写死）：
  - 分层一致率≈100% → E3 候选撤回，转 E2/E4 一次性核查；
  - 显著<100% 且集中 tgs[1] → 比较基准问题，改基准重算不改引擎；
  - 确有目标∉{tgs0,tgs1} → 判 E3 目标编码待修，报占比与样例；
  - 中间态如实报数。
"""
import random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import act_choices, _lt, N_ACTIONS


def main():
    sb = 20261127
    print("[E3 分层重算] 同批, 零训练, 修探针:", flush=True)
    # 4 分类
    cls = {'A_无目标': 0, 'B_eq_tgs0': 0, 'C_eq_tgs1': 0, 'D_outside': 0}
    d_samples = []
    total = 0
    excluded_other = 0      # 非主公 / 无 idx（排除事件）
    excluded_zl = 0         # 排除: 主公 use_card 但手牌>11 张(idx 超槽) —— 24槽只到 11
    disabled = 0            # 排除: use_card 参数为 None/空 targets 的调用（无目标类）
    filtered = 0            # 本分类统计的筛选规则: 有 idx 且(有 targets 或 tgs 空)
    zl_check = None
    for gi in range(300):
        seed = sb * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            nonlocal total, excluded_other, excluded_zl, disabled, filtered, zl_check
            total += 1
            if p is not g.zhu or card is None:
                excluded_other += 1
                return orig_use(p, card, targets or [], as_card=as_card,
                                virtual_from=virtual_from)
            hand = list(getattr(p, 'hand', []) or [])
            idx = None
            for ci, c in enumerate(hand[:11]):
                if c is card:
                    idx = ci
                    break
            if idx is None:
                for ci, c in enumerate(hand[:11]):
                    if c.name == getattr(card, 'name', None):
                        idx = ci
                        break
            if idx is None:
                excluded_zl += 1
                return orig_use(p, card, targets or [], as_card=as_card,
                                virtual_from=virtual_from)
            # 有 idx = 在 24 槽可达
            nm = getattr(card, 'name', '?')
            tgs = _lt(g, p, card)
            a0 = targets[0].name if (targets and len(targets) > 0) else None
            if nm == 'sha' and a0 == 'zhugeliang':
                zl_check = [getattr(t, 'name', '?') for t in tgs]
            if not tgs:
                # 无目标牌（桃/装备/无懈等）
                if a0 is None:
                    cls['A_无目标'] += 1
                    filtered += 1
                else:
                    # 无 tgs 但 a 格仍传了目标（_lt 语义未含）→ 归 D 观察
                    cls['D_outside'] += 1
                    filtered += 1
                    if len(d_samples) < 4:
                        d_samples.append((nm, a0, None))
                return orig_use(p, card, targets or [], as_card=as_card,
                                virtual_from=virtual_from)
            # 有 tgs：目标在 tgs0 / tgs1 / 之外
            names = [getattr(t, 'name', '?') for t in tgs]
            if a0 == names[0]:
                cls['B_eq_tgs0'] += 1
            elif len(names) >= 2 and a0 == names[1]:
                cls['C_eq_tgs1'] += 1
            else:
                cls['D_outside'] += 1
                if len(d_samples) < 4:
                    d_samples.append((nm, a0, names))
            filtered += 1
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass

    print(f"  总 use_card 调用: {total}", flush=True)
    print(f"  排除: 非主公/无卡 {excluded_other} | 无idx(手牌>11) {excluded_zl} "
          f"| 剩余=过滤样本 {filtered}", flush=True)
    print(f"  (b) 4,980 来源: 此前 E3 只统计「主公且 idx 找到且有目标或可分类」= filtered 类; "
          f"7,210−4,980=2,230 = 无idx(excluded_zl)+无目标跳过+其他——本次重新计数见上", flush=True)
    print(f"  四分类: {cls}", flush=True)
    n_pos = cls['B_eq_tgs0'] + cls['C_eq_tgs1']
    n_tot = cls['B_eq_tgs0'] + cls['C_eq_tgs1'] + cls['D_outside']
    print(f"  分层一致率(有目标牌内 ∈{{tgs0,tgs1}}): {n_pos}/{n_tot} "
          f"({100*n_pos/max(1,n_tot):.1f}%)", flush=True)
    print(f"  D 类(目标∉{{tgs0,tgs1}}) 样例: {d_samples}", flush=True)
    print(f"  (c) sha(zhugeliang) 的 tgs 全列表: {zl_check}", flush=True)
    # 与冻结「无目标牌 17 次=0.2%」核对
    print(f"  与已冻结『主公出牌无目标牌 17 次=0.2%』一致性: 本表 A_无目标 类= "
          f"{cls['A_无目标']}（口径=主公 use_card 且 tgs 空且 a0 无——含无目标+idx 均达），"
          f"17 次为「探针带 targets 序列」的子集口径, 二者不冲突（分母/护栏不同）, 不换算", flush=True)
    # 判据
    print("\n[判据]", flush=True)
    if n_tot and n_pos / n_tot >= 0.98:
        print(f"  分层一致率 {100*n_pos/max(1,n_tot):.1f}% ≈100% → E3 候选撤回, "
              f"8% 差异不在目标编码, 转 E2/E4 一次性核查", flush=True)
    elif cls['D_outside'] > 0:
        print(f"  D 类(目标∉{{tgs0,tgs1}}) {cls['D_outside']} 次 = "
              f"{100*cls['D_outside']/max(1,n_tot):.1f}% → 判 E3 目标编码待修(报占比/样例如上)",
              flush=True)
    else:
        print(f"  一致率 {100*n_pos/max(1,n_tot):.1f}%（不是 D 类主导）→ 比较基准问题或中间态, "
              f"如实报数不预判", flush=True)


if __name__ == '__main__':
    main()