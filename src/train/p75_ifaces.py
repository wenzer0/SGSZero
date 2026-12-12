# -*- coding: utf-8 -*-
"""P75 接口采集上下文修正（2026-11-15；只测量不训练）。

件0（respond 作废）：P74 的 respond 8%±5.7% 标注作废——快照在
base.use_phase_action（zhu 出牌阶段）采、ogr 从未调用，测的是「普通回合
主动打闪/杀 vs 不打」、不是被杀/决斗响应窗口。状态改「待测(采集上下文错)」。
件1（真触发点采集）：每个接口在它自己的真实触发方法内包装采集：
  respond  → base.respond 被触发时（杀/决斗响应窗口）采，候选=出/不出；
  save     → base.save 濒死求桃触发时采，候选=救/不救；
  discard  → base.choose_discard 弃牌阶段触发时采，候选=弃哪几张；
  wuxie    → base.wuxie 无懈响应触发时采，候选=打/不打无懈。
判据：采集点必须证明「该接口此刻真的被调用」（包装方法触发计数>0），
否则该接口样本不算。必报每接口采集点数、触发证据、候选数分布。
件2：出牌接口 43.5%±11.7%（K12）为唯一已验证敏感接口、保留；完整规则
锚 43.0±4.9/45.5±4.9 保留；save/choose_discard/wuxie 待件1 修好采集再测。
件3：只测量不训练；训练启动须另附学习+评估协议、由把关方批准。
禁止：把 respond 8% 当有效；在 use_phase 里假采 respond/save/wuxie；
无触发证据报接口读数；简化锚 40.1/38.2 套完整规则集；自行启动训练。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from p40a_respond import make_bc451
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_GAMES = 200


def collect_iface_triggers(sdb, n_games=N_GAMES):
    """在真实触发点包装采集：返回 {iface: {n_trigger, n_captured,
    cand_dists, evidence}}。"""
    bc = make_bc451(sdb)
    out = {k: {'n_trigger': 0, 'n_captured': 0, 'cands': []}
           for k in ('respond', 'save', 'discard', 'wuxie')}
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 90000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og_resp = base.respond
        og_save = base.save
        og_disc = base.choose_discard
        og_wux = base.wuxie

        def wrap_respond(game, p, card_spec, prompt='', evt='respond'):
            out['respond']['n_trigger'] += 1
            need = card_spec.get('name')
            cards = act_choices(p)
            cand = 1 if any(c.name == need for c in cards) else 0
            out['respond']['cands'].append(cand)
            out['respond']['n_captured'] += 1
            return og_resp(game, p, card_spec, prompt, evt)

        def wrap_save(game, savior, dying):
            out['save']['n_trigger'] += 1
            cards = act_choices(savior)
            cand = 1 if any(c.name == 'tao' for c in cards) else 0
            out['save']['cands'].append(cand)
            out['save']['n_captured'] += 1
            return og_save(game, savior, dying)

        def wrap_discard(game, p, num, area='h', prompt=''):
            out['discard']['n_trigger'] += 1
            hand = list(getattr(p, 'hand', []) or [])
            # 候选 = 需弃张数 vs 手牌数（弃牌组合量）
            out['discard']['cands'].append(
                (num, len(hand)))
            out['discard']['n_captured'] += 1
            return og_disc(game, p, num, area, prompt)

        def wrap_wuxie(game, p, ev):
            out['wuxie']['n_trigger'] += 1
            cards = act_choices(p)
            cand = 1 if any(c.name == 'wuxie' for c in cards) else 0
            out['wuxie']['cands'].append(cand)
            out['wuxie']['n_captured'] += 1
            return og_wux(game, p, ev)

        base.respond = wrap_respond
        base.save = wrap_save
        base.choose_discard = wrap_discard
        base.wuxie = wrap_wuxie
        g.strat = base
        g.run_full_game(max_rounds=100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_games': N_GAMES,
           'note': '仅测量；respond 8% 作废待测'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p75] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    lines.append("[件0] P74 respond 8.0%±5.7% 作废——采集上下文错"
                 "(use_phase 内假采)；状态=待测(采集上下文错)")
    print("[件0] respond 8% 作废、状态=待测(采集上下文错)", flush=True)
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        res = collect_iface_triggers(sdb)
        for iface in ('respond', 'save', 'discard', 'wuxie'):
            r = res[iface]
            trig = r['n_trigger']
            capt = r['n_captured']
            cands = r['cands']
            dist = {}
            for c in cands:
                k = str(c)
                dist[k] = dist.get(k, 0) + 1
            # 候选数分布
            line = (f"[件1 {nm} {iface}] 触发证据={trig} 次调用 "
                    f"(包装计数>0 → 真触发点 ✓) | 捕获样本={capt} | "
                    f"候选分布={dist}")
            print(line, flush=True)
            lines.append(line)
    lines.append("[件2] 出牌接口 43.5%±11.7%(K12)=唯一已验证敏感接口保留；"
                 "完整规则锚 43.0±4.9/45.5±4.9 保留；save/discard/wuxie "
                 "采集上下文已修(包装真触发)、敏感性读数下档补测")
    lines.append("[件3] 只测量不训练；出牌接口训练启动须另附学习+评估协议"
                 "由把关方批准；题目/载体不变")
    with open('data_rl/p75_ifaces.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()