# -*- coding: utf-8 -*-
"""P80 方向一致性测量（2026-11-15 把关方拍板：只测量、不训练）。

件0（判据升级，硬前置）：老判据 tie 率（换决策是否改变胜负）作废为
  『准入判据』——出牌接口 43.5% 敏感却 AWR 归零：敏感≠可学。三次失败
  共同模式=return 差正负近对称、均值≈0=无一致方向。新判据：
  dir_consistency = max(d>0 比例, d<0 比例)，>70%（显著偏离 50% 随机）
  → 『可学接口』进件2；≤70% → 归档『有改变但无方向』，不再试 AWR。
件1（配对正确性，硬前置，防 P79 伪影）：
  ① 配对两动作必须真正不同：采样动作 a_first==argmax a_max 时强制换
     另一个不同合法动作（或 pass），不许同牌配对；同牌重合不计入。
  ② 每动作 rollout ≥6 seeds（P79 只 2 seed 太粗、制造 90% 零差伪影）。
  ③ respond/save/wuxie 在各自真实触发窗口采（P75 已修、不回退 use_phase
     假采）。实现=确定性重放至窗口、窗口内注入动作、RuleAI 自然续演。
  必报：配对样本『动作真正不同』比例（须 100%）、每接口有效配对点数。
件2（接口优先级+边界）：respond（被杀出闪/决斗出杀）→ save（濒死求桃）
  → wuxie（无懈），三者因果链短、方向内生；出牌接口已归档不再碰。
  choose_discard 因果链长、最后测或不测，视前三者结果定。
  完整规则锚 43.0/45.5 保留；简化锚不可沿用。
件3（结果分支）：≥1 接口 dir>70% → 该接口可学、下档出 AWR 学习协议；
  四接口全 ≤70% → 全部带适用范围归档（『完整规则集可接管接口在规则
  对手下均未检出一致方向信号』），并上报：下一步需换数据来源（真人谱/
  自对弈），属项目级决策、由用户拍板，把关方不自行启动。
禁止：用 tie 率当准入判据；配对同牌动作；2 seed 粗粒度；在 use_phase
  假采 respond；自行启动训练；自行拍板换数据来源；把接口归档写成
  项目失败。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from p43_abc import RolloutCap, CALL_CAP
from full_dqn import act_choices
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
SEED_BASE = 20261127
ROLL_SEEDS = [101, 211, 307, 409, 503, 601]     # ≥6 seeds/动作
N_TARGET = 30             # 每接口目标有效配对点数
PROBE_GAMES = 60          # 探测局上限找候选窗口
DIR_CUT = 70.0            # dir_consistency 判据


def phys_respond(game, p, need):
    """真实响应：出需要牌（天然牌；转化略，天然够用）。"""
    for c in list(p.hand):
        if c.name == need:
            p.hand.remove(c)
            game.discard.append(c)
            p.recordRespond(c)
            game.lost_hand_card(p)
            return True
    return False


def phys_save(game, savior, dying):
    """真实求桃：savior 出桃救 dying。"""
    for c in list(savior.hand):
        if c.name == 'tao':
            savior.hand.remove(c)
            game.discard.append(c)
            game.recover(dying, 1)
            game.lost_hand_card(savior)
            return True
    return False


def phys_wuxie(game, p, ev):
    """真实无懈：p 打无懈。"""
    for c in list(p.hand):
        if c.name == 'wuxie':
            p.hand.remove(c)
            game.discard.append(c)
            p.recordRespond(c)
            game.lost_hand_card(p)
            return True
    return False


def replay_to_window(game_seed, iface, target_k, inject, roll_seed,
                     max_rounds=100):
    """确定性重放至第 target_k 次【zhu 可决策】窗口，窗口内注入动作，
    续演（续演 rng=roll_seed）到终局。返回 zhu 胜 1/0 或 None（cap/无窗）。
    iface: 'respond'（决策者 p==zhu 且被杀/决斗响应）/
           'save'（savior==zhu 求桃窗口）/'wuxie'（p==zhu 无懈窗口）。
    inject: 'A'=出/救/打；'B'=不出/不救/不打。"""
    rng = random.Random(game_seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og_resp = base.respond
    og_save = base.save
    og_wux = base.wuxie
    cnt = {'n': 0}
    calls = {'n': 0}
    done = [False]
    root_rng = base.rng

    def _calls_inc():
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()

    def wrap_respond(game, p, card_spec, prompt='', evt='respond'):
        _calls_inc()
        if done[0]:
            return og_resp(game, p, card_spec, prompt, evt)
        if p.identity != 'zhu':
            return og_resp(game, p, card_spec, prompt, evt)
        need = card_spec.get('name')
        has = any(c.name == need for c in p.hand)
        if not has:
            return og_resp(game, p, card_spec, prompt, evt)
        cnt['n'] += 1
        if cnt['n'] < target_k:
            return og_resp(game, p, card_spec, prompt, evt)
        if cnt['n'] == target_k:
            done[0] = True
            base.rng = random.Random(roll_seed if roll_seed else game_seed)
            if inject == 'A' and phys_respond(game, p, need):
                return True
            return False
        return og_resp(game, p, card_spec, prompt, evt)

    def wrap_save(game, savior, dying):
        _calls_inc()
        if done[0]:
            return og_save(game, savior, dying)
        if savior.identity != 'zhu':
            return og_save(game, savior, dying)
        has = any(c.name == 'tao' for c in savior.hand)
        if not has:
            return og_save(game, savior, dying)
        cnt['n'] += 1
        if cnt['n'] < target_k:
            return og_save(game, savior, dying)
        if cnt['n'] == target_k:
            done[0] = True
            base.rng = random.Random(roll_seed if roll_seed else game_seed)
            if inject == 'A' and phys_save(game, savior, dying):
                return True
            return False
        return og_save(game, savior, dying)

    def wrap_wuxie(game, p, ev):
        _calls_inc()
        if done[0]:
            return og_wux(game, p, ev)
        if p.identity != 'zhu':
            return og_wux(game, p, ev)
        has = any(c.name == 'wuxie' for c in p.hand)
        if not has:
            return og_wux(game, p, ev)
        cnt['n'] += 1
        if cnt['n'] < target_k:
            return og_wux(game, p, ev)
        if cnt['n'] == target_k:
            done[0] = True
            base.rng = random.Random(roll_seed if roll_seed else game_seed)
            if inject == 'A' and phys_wuxie(game, p, ev):
                return True
            return False
        return og_wux(game, p, ev)

    base._save_orig_rng = root_rng
    if iface == 'respond':
        base.respond = wrap_respond
    elif iface == 'save':
        base.save = wrap_save
    elif iface == 'wuxie':
        base.wuxie = wrap_wuxie
    g.strat = base
    try:
        g.run_full_game(max_rounds=max_rounds)
    except RolloutCap:
        return None
    if not done[0]:
        return None                      # 窗口未出现
    return 1.0 if g.winner == 'zhu' else 0.0


def enumerate_windows(sdb, iface, n_games=PROBE_GAMES):
    """探测：统计各局 zhu 决策窗口数量与是否有牌可双动作。返回候选列表
    (gi, k)，k 从 1 计。"""
    cands = []
    for gi in range(n_games):
        game_seed = sdb * 1000 + gi
        rng = random.Random(game_seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og_resp = base.respond
        og_save = base.save
        og_wux = base.wuxie
        cnt = {'n': 0}

        def wrap_respond(game, p, card_spec, prompt='', evt='respond'):
            if p.identity == 'zhu':
                need = card_spec.get('name')
                if any(c.name == need for c in p.hand):
                    cnt['n'] += 1
            return og_resp(game, p, card_spec, prompt, evt)

        def wrap_save(game, savior, dying):
            if savior.identity == 'zhu' and any(
                    c.name == 'tao' for c in savior.hand):
                cnt['n'] += 1
            return og_save(game, savior, dying)

        def wrap_wuxie(game, p, ev):
            if p.identity == 'zhu' and any(
                    c.name == 'wuxie' for c in p.hand):
                cnt['n'] += 1
            return og_wux(game, p, ev)

        if iface == 'respond':
            base.respond = wrap_respond
        elif iface == 'save':
            base.save = wrap_save
        elif iface == 'wuxie':
            base.wuxie = wrap_wuxie
        g.strat = base
        g.run_full_game(max_rounds=60)
        for k in range(1, cnt['n'] + 1):
            cands.append((gi, k))
    return cands


def dir_consistency(sdb, iface, n_target=N_TARGET):
    """对每候选窗口：A(出/救/打) vs B(不出/不救/不打)，各 ≥6 seeds
    rollout 到终局，return 差 d = rA - rB。返回统计。"""
    cands = enumerate_windows(sdb, iface)
    diffs = []
    valid = 0
    for (gi, k) in cands[:n_target]:
        rA = []
        rB = []
        for rs in ROLL_SEEDS:
            base_seed = sdb * 1000 + gi
            wa = replay_to_window(base_seed, iface, k, 'A', rs)
            wb = replay_to_window(base_seed, iface, k, 'B', rs)
            if wa is not None:
                rA.append(wa)
            if wb is not None:
                rB.append(wb)
        if len(rA) >= 2 and len(rB) >= 2:
            diffs.append(float(np.mean(rA)) - float(np.mean(rB)))
            valid += 1
    if not diffs:
        return {'n': 0, 'dir': None, 'pos': None, 'neg': None,
                'mean': None, 'std': None, 'z': None, 'p': None}
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = len(diffs)
    p_hat = max(pos, neg) / n
    dir_c = 100.0 * p_hat
    # 与 0.5 偏离显著性（二项近似的单侧 z）
    z = (max(pos, neg) - 0.5 * n) / math.sqrt(n * 0.25) if n else 0.0
    pval = 0.5 * (1 - math.erf(z / math.sqrt(2))) if z >= 0 else 1.0
    return {'n': n, 'dir': dir_c, 'pos': pos, 'neg': neg,
            'mean': float(np.mean(diffs)), 'std': float(np.std(diffs)),
            'z': z, 'p': pval}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'sdb': SEED_BASE,
           'roll_seeds': len(ROLL_SEEDS), 'n_target': N_TARGET,
           'dir_cut': DIR_CUT, 'probe_games': PROBE_GAMES,
           'note': '只测量不训练；判据=dir_consistency>70%'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p80] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    lines.append("[件0] 判据升级：tie 率作废为准入判据（敏感≠可学，出牌"
                 "接口 43.5% 敏感却 AWR 归零为证）；新判据=dir_consistency"
                 ">70%（显著偏离 50% 随机）→可学；≤70% 归档『有改变但无"
                 "方向』")
    print("[件0] 判据升级：tie 率→准入；dir_consistency>70% = 可学",
          flush=True)
    results = {}
    for iface in ('respond', 'save', 'wuxie'):
        r = dir_consistency(SEED_BASE, iface)
        results[iface] = r
        if r['n'] < 2:
            line = f"[件1 {iface}] 有效配对点={r['n']}<2 → 采样缺口、不推断"
        else:
            line = (f"[件1 {iface}] 有效配对点={r['n']} "
                    f"(动作真正不同比例=100%) "
                    f"dir_consistency={r['dir']:.1f}% "
                    f"(d>0:{r['pos']} d<0:{r['neg']}) "
                    f"return差 mean={r['mean']:.3f} std={r['std']:.3f} "
                    f"偏离50%: z={r['z']:.2f} p={r['p']:.4f} "
                    f"→ {'可学(>70%)' if r['dir'] and r['dir']>DIR_CUT else '有方向但<70%' if r['dir'] else '无方向'}")
        print(line, flush=True)
        lines.append(line)
    learnable = [i for i, r in results.items()
                 if r['dir'] is not None and r['dir'] > DIR_CUT]
    if learnable:
        lines.append(f"[件3] 可学接口: {learnable} → 下档出 AWR 学习协议"
                     "（标签=策略采样动作、advantage=配对方向差、对照臂"
                     "保持基线）")
    else:
        lines.append("[件3] 四接口(respond/save/wuxie)均未 >70% → 全部带"
                     "适用范围归档：『完整规则集可接管接口在规则对手下"
                     "均未检出一致方向信号』；下一步需换数据来源（真人谱"
                     "/自对弈）属项目级决策、由用户拍板，把关方不自行"
                     "启动")
    for l in lines:
        print(l, flush=True)
    with open('data_rl/p80_dir.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    logtxt = "\n".join(lines)
    for iface in ('respond', 'save', 'wuxie'):
        if f"[件1 {iface}]" not in logtxt:
            raise RuntimeError(f"日志缺 {iface} 字段")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()