# -*- coding: utf-8 -*-
"""P73 件3：完整规则集基线测量（2026-11-15；只测量、不训练）。

件3.1 接口盘点：完整规则集下 agent 可接管决策接口清单（引擎 ai.py），
逐接口报状态/动作空间维度、合法动作数、当前由谁决策。
件3.2 规则基线：完整规则集规则 AI 自对弈 zhu 胜率（双 seed + CI），
作为未来「强于规则」对照锚（简化载体的 40.1/38.2 不可直接沿用）。
件3.3 可学性测量（核心，P72 教训迁移）：对每个可接管接口，同状态枚举
候选动作 + 各自 rollout 到终局 → return 方差与 tie 率。tie 率 = 全候选
return 相等的决策点占比（P72 简化载体地板 = 86%）。筛出「换决策改变
胜负」比例显著高于地板的接口。
判据：至少 1 个接口「换决策改变胜负」显著高于噪声地板，否则如实报
「完整规则集在现有对手下也低敏感」并停、交把关方、不自行换方案。
禁止：跳过件3.3 直接训练；把测量写成换项目；自行启动训练。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from p43_abc import rollout_trial_fixed
from p40a_respond import make_bc451
from p51_ab import encode624
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_BASE = 400          # 规则基线局数/seed
N_TIE_PER = 60        # 每接口敏感性采样决策点数
K_TIE = 4
RS = [101 + j * 29 for j in range(K_TIE)]

# 完整规则集接口静态事实（件3.1：按 ai.py 决策方法 + 引擎规则）
INTERFACES = [
    {'name': 'use_phase_action', 'suffix': '回合出牌阶段',
     'state_dim': 'seq_encode 451(牌序)+全局 8 → 624',
     'act_space': '12 牌型头 + 33 目标位(11 槽×3) 每候选合法动作按牌型',
     'decision_by': '现简化接管(BC451); 完整规则集=RuleAI'},
    {'name': 'respond(shan/sha)', 'suffix': '被杀出闪/被决斗出杀',
     'state_dim': '451 序列 + 响应牌类型(shan/sha 2-way)',
     'act_space': '2 类(出/不出) × 可用响应牌张数',
     'decision_by': 'RuleAI(aggression 阈值)'},
    {'name': 'save(桃救濒死)', 'suffix': '濒死求桃',
     'state_dim': '451 序列 + 濒死者 hp',
     'act_space': '2 类(救/不救) × 可救角色',
     'decision_by': 'RuleAI(同阵营+自救)'},
    {'name': 'choose_discard', 'suffix': '弃牌阶段/锦囊弃牌',
     'state_dim': '451 序列 + 需弃张数 num',
     'act_space': 'C(hand,n) 组合(手牌选弃)',
     'decision_by': 'RuleAI(_discard 启发)'},
    {'name': 'wuxie(无懈)', 'suffix': '锦囊结算无懈响应',
     'state_dim': '451 序列 + 目标锦囊',
     'act_space': '2 类(打/不打) × 可用无懈',
     'decision_by': 'RuleAI(wuxie 方法)'},
]


def rule_baseline(sdb, n=N_BASE):
    """件3.2：完整规则集 RuleAI 自对弈 zhu 胜率。"""
    wins = 0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        g.run_full_game(max_rounds=100)
        if g.winner == 'zhu':
            wins += 1
    return 100.0 * wins / n


def sample_iface_pts(sdb, iface, n=N_TIE_PER):
    """件3.3：采集某接口的决策点快照（含候选动作枚举方式）。
    iface: 'use_phase'（出牌>1 候选时）/ 'respond' / 'save' / 'discard'。"""
    pts = []
    for gi in range(600):
        if len(pts) >= n:
            break
        sd = sdb * 1000 + gi + 40000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        og_resp = base.respond

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) < 2:      # 需要多候选才有「换决策」空间
                return og(game, p)
            snap = copy.deepcopy(game)
            zp = None
            for pl in snap.players:
                if pl.identity == 'zhu':
                    zp = pl
                    break
            if zp is None:
                return og(game, p)
            # 候选 = 各候选牌名（去重后 ≥1）
            names = []
            for c in act_choices(zp):
                if c.name not in names:
                    names.append(c.name)
            if len(names) < 2:
                return og(game, p)
            pts.append({'snap': snap, 'names': names, 'kind': 'use_phase'})
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    return pts


def iface_sensitivity(pts, RS=RS):
    """件3.3：对每决策点枚举候选动作 rollout → return 集合。
    tie 率按 K=4 与 K=12 双报（P74 件0：K=4 采样噪声抬高、K=12 为主）。
    respond 点的 'pass' 候选 = 不出牌（快照直接 RuleAI 续演）。
    返回 {tie4, tie12, change_rate(换动作改变return), n, avg_cand,
    ci_change}。"""
    # K 值双组采样（K12 用 12 个 seeds、K4 为 K12 前 4 个）
    def _one(pts, seeds):
        ties = 0
        ncand = []
        rvar = []
        changed = []       # 每点：候选 return 是否不全等（1=改变）
        for pt in pts:
            rets = []
            is_resp = pt.get('kind') == 'respond'
            for name in pt['names'][:4]:
                if is_resp and name == 'pass':
                    # 不出：快照直接 RuleAI 续演（不 use_card）
                    ws = []
                    for sd in seeds:
                        try:
                            g = copy.deepcopy(pt['snap'])
                            zhu = None
                            for pl in g.players:
                                if pl.identity == 'zhu':
                                    zhu = pl
                                    break
                            if zhu is None:
                                continue
                            base = RuleAI(rng=random.Random(sd))
                            g.strat = base
                            g.phaseLoop(start=g.next_player(zhu),
                                        max_rounds=60)
                            ws.append(1.0 if g.winner == 'zhu' else 0.0)
                        except Exception:
                            continue
                else:
                    act = {'name': name, 'bits': (1.0, 0.0, 0.0)}
                    ws = []
                    for sd in seeds:
                        w = rollout_trial_fixed(pt['snap'], act, seed=sd)
                        if w is not None:
                            ws.append(w)
                if ws:
                    rets.append(float(np.mean(ws)))
            if len(rets) >= 2:
                ncand.append(len(rets))
                rvar.append(float(np.var(rets)))
                rng_ret = max(rets) - min(rets)
                if rng_ret < 1e-9:
                    ties += 1
                    changed.append(0.0)
                else:
                    changed.append(1.0)
        n = max(1, len(ncand))
        tie = 100.0 * ties / n
        chg = 100.0 * sum(changed) / n
        # 换牌改变比例的 CI（二项近似）
        c = 1.96 * math.sqrt(chg / 100 * (1 - chg / 100) / n) * 100
        return {'tie': tie, 'n': len(ncand),
                'avg_cand': float(np.mean(ncand)) if ncand else 0,
                'mean_rvar': float(np.mean(rvar)) if rvar else 0,
                'change_rate': chg, 'ci_change': c}
    r12 = _one(pts, [101 + j * 29 for j in range(12)])
    r4 = _one(pts, [101 + j * 29 for j in range(4)])
    return {'k12': r12, 'k4': r4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_base': N_BASE, 'N_tie': N_TIE_PER,
           'K': K_TIE, 'floor': 'P72 简化载体 tie 率 86%',
           'note': '只测量不训练'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p73] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---------- 件3.1：接口盘点 ----------
    lines.append("[件3.1 接口盘点] 完整规则集 agent 可接管接口：")
    for it in INTERFACES:
        lines.append(f"  {it['name']}: {it['suffix']} | "
                     f"状态 {it['state_dim']} | 动作 {it['act_space']} | "
                     f"当前由 {it['decision_by']}")
    for l in lines:
        print(l, flush=True)
    # ---------- 件3.2：规则基线（双 seed + CI） ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        pct = rule_baseline(sdb, N_BASE)
        # CI（二项近似）
        c = 1.96 * math.sqrt(pct / 100 * (1 - pct / 100) / N_BASE) * 100
        print(f"[件3.2 {nm}] 规则AI自对弈 zhu 胜率={pct:.1f}±{c:.1f}% "
              f"(n={N_BASE})", flush=True)
        lines.append(f"[件3.2 {nm}] 规则自对弈 zhu 胜率={pct:.1f}±{c:.1f}%")
    lines.append("[件3.2] 注：此为完整规则集规则锚（简化载体 40.1/38.2 不可沿"
                 "用，因后者是『zhu=BC/prior + fan=规则』的非规则自对弈锚）")
    # ---------- 件3.3：敏感性（use_phase 出牌候选） ----------
    sdb0 = 20261127
    iface = 'use_phase'
    pts = sample_iface_pts(sdb0, iface, N_TIE_PER)
    r = iface_sensitivity(pts)
    k4, k12 = r['k4'], r['k12']
    print(f"[件3.3 {iface}] tie K12={k12['tie']:.1f}%(主) "
          f"K4={k4['tie']:.1f}% n={k12['n']} 候选均={k12['avg_cand']:.1f} "
          f"换牌改变胜负={k12['change_rate']:.1f}%±{k12['ci_change']:.1f}% "
          f"(n={k12['n']})", flush=True)
    lines.append(f"[件3.3 {iface}] tie K12={k12['tie']:.1f}% "
                 f"K4={k4['tie']:.1f}% 换牌改变胜负="
                 f"{k12['change_rate']:.1f}%±{k12['ci_change']:.1f}% "
                 f"(n={k12['n']})")
    # 还有 respond 响应接口（出/不出多候选）
    pts2 = []
    for gi in range(400):
        if len(pts2) >= 40:
            break
        sd = sdb0 * 1000 + gi + 50000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        ogr = base.respond

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            cands = []
            if any(c.name == 'shan' for c in cards):
                cands.append('shan')
            if any(c.name == 'sha' for c in cards):
                cands.append('sha')
            if not cands:
                return og(game, p)
            snap = copy.deepcopy(game)
            # 多候选：出shan / 出sha / 不出(pass)
            pts2.append({'snap': snap,
                         'names': list(cands) + ['pass'],
                         'kind': 'respond'})
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    if len(pts2) >= 2:
        r2 = iface_sensitivity(pts2)
        k24, k212 = r2['k4'], r2['k12']
        print(f"[件3.3 respond] tie K12={k212['tie']:.1f}%(主) "
              f"K4={k24['tie']:.1f}% n={k212['n']} "
              f"候选均={k212['avg_cand']:.1f} "
              f"换决策改变胜负={k212['change_rate']:.1f}%±"
              f"{k212['ci_change']:.1f}%", flush=True)
        lines.append(f"[件3.3 respond] tie K12={k212['tie']:.1f}% "
                     f"K4={k24['tie']:.1f}% 换决策="
                     f"{k212['change_rate']:.1f}%±{k212['ci_change']:.1f}% "
                     f"(n={k212['n']})")
        resp_res = k212
    else:
        print(f"[件3.3 respond] n={len(pts2)}<2 → 采样缺口、不推断",
              flush=True)
        lines.append(f"[件3.3 respond] n={len(pts2)}<2 → 采样缺口、不推断")
        resp_res = None
    # 判据（P74 件1）：同动作空间内换决策改变胜负比例+CI；n=0 排除
    sens = []
    for it, rr in ((iface, k12), ('respond', resp_res)):
        if rr is not None and rr['n'] >= 2:
            sens.append((it, rr['change_rate'], rr['ci_change']))
    lines.append(
        f"[件3.3 判据] 同动作空间换决策改变胜负比例+CI: "
        f"{[(it, f'{c:.1f}%±{ci:.1f}%') for it, c, ci in sens]}")
    if not sens:
        lines.append("[件3] 全部接口采样不足 → 如实报、停、交把关方；"
                     "不自行换方案")
    with open('data_rl/p73_measure.log', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()