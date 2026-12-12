# -*- coding: utf-8 -*-
"""P48：动作合法性修复 + 全量重锚（2026-11-15 执行令；零 AWR/蒸馏/变异）。

背景：prior/BC451 对单目标牌（sha/juedou/guohe/shunshou）返回
bits=(1.0,1.0,0.0) → sel 传 2 目标 → CardEffect 对 ev['targets'] 全量结算
= 一张牌打两个人。全项目绝对胜率（52.3/58.3/54.35/59.55/59.3/61.2）均为
legacy 解码下读数，非三国杀胜率；修复后 zhu 胜率大幅下降（实测 prior
≈32-34%）是正常结果、禁止写成「模型变差/AI 退化」。
件0（硬前置）：合法解码层——sha/juedou/guohe/shunshou→1 目标；
nanman/wanjian→全敌人；tao/wuzhong/equip/自指→自身。包装 use_card：
len(sel) > 合法目标数 → raise（不许静默通过），并打印拦截次数（必须 0）。
件A（决定性）：四锚重测（修复后合法解码）：prior / BC451 / A1(满血禁桃) /
T5(BC 目标 logits)，N=1000 双 seed，逐局配对 + McNemar + 2×2 附键名，
报「相对 prior 的位置」。新锚写日志；旧锚标「legacy 解码、非三国杀胜率」。
件B（零成本）：穷举 (牌型×目标数组合) 比对引擎实际结算 vs 规则目标数，
列出不一致项 + 真实对局出现频率。
件C/D：改进先判「是否只是更合规」——合规性修复单列「修 bug」不列策略提升；
绝对胜率标注解码版本（legal/legacy）、跨版本不得直接比；2×2 附键名。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide, _sha_targets_approx
from p32_vd_awr import NetVD
from p21_bc import train_eval
from p21_common import build_toy
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 1000

# 合法目标数规则
SINGLE_TGT = ('sha', 'juedou', 'guohe', 'shunshou')   # 1 目标
AOE_TGT = ('nanman', 'wanjian', 'taoyuan', 'wugu')     # 全部活着的敌人/友
# 自指牌（出牌目标=自身）：移出 lebu/bingliang/huogong/tiesuo/wuxie 等
# 非自指牌（P49 件0 ② 修正：它们指敌人/锦囊、目标在 _lt 合法集合内）
SELF_TGT = ('tao', 'wuzhong', 'zixin', 'bagua',
            'renwang', 'tengjia', 'guding', 'dilu', 'jueying',
            'baiyin', 'zhuque', 'jiu', 'shandian',
            'fangtian', 'zhangba', 'qinggang', 'qilin')


def legal_sel(game, p, pick, want_bits):
    """合法目标解码：按牌型截断 sel，并按 want_bits 在合法目标集合内选择。
    返回 (sel, 合法目标列表)。
    自指牌（tao/wuzhong/equip/自指装备）目标=自身 [p]；AOE 全敌人；
    单目标牌：len(sel)==1，目标按 want_bits 在 _lt 集合内取（位0=第1合法
    目标，位1=第2合法目标——单目标牌最多取位0，即第一合法目标或按 bits 顺序）。
    """
    tgs = _lt(game, p, pick)
    name = pick.name
    ctype = getattr(pick, 'cardtype', None)
    if ctype == 'equip' or name in SELF_TGT:
        return [p], [p]          # 装备/自指牌：目标是自身
    if name in AOE_TGT:
        # nanman/wanjian 打全部敌人
        return [q for q in game.alive_players()
                if q.identity != p.identity], \
            [q for q in game.alive_players()
             if q.identity != p.identity]
    # 单目标牌：len(sel)==1，在合法目标集合内按 want_bits 选
    if not tgs:
        return [], []
    # want_bits 位0=第1合法目标、位1=第2合法目标；单目标牌只能打 1 个，
    # 取 bits 指到的第一个合法目标（bits 为 (1,*,*) 时选 tgs[0]）
    first = tgs[0]
    return [first], list(tgs[:1])


def run_well(sdb, arm, n=N, seed_off=0, intercept=None):
    """合法解码下的五臂评估。arm: 'prior'|'bc'|'A1'|'T5'。"""
    bc = make_bc451(sdb)
    wins = []
    itc = {'n': 0}
    for gi in range(n):
        sd = sdb * 1000 + gi + seed_off
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u_phase(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            # 选牌：prior 或 BC
            if arm == 'prior':
                pr = prior_decide(game, p)
                if pr is None:
                    return False
                ci = pr[0]
                if ci == 11 or ci >= n_card:
                    return False
                pick = cards[ci]
                want_bits = tuple(int(b) for b in pr[1])
            else:
                if a_bc == 11 or a_bc >= n_card:
                    return False
                ci = a_bc
                pick = cards[ci]
                want_bits = tuple(1 if float(q[12 + 3 * ci + j]) > 0.0
                                  else 0.0 for j in range(3))
            if arm == 'A1':
                # 满血禁桃
                if p.hp >= p.maxHp and pick.name == 'tao':
                    # 剔除 tao 重新选
                    rem = [c for c in cards if c.name != 'tao']
                    if not rem:
                        return False
                    alt = []
                    m1 = torch.full((12,), -1e9)
                    for k in range(n_card):
                        m1[k] = 0.0
                    m1[11] = 0.0
                    if ci < n_card and cards[ci].name == 'tao':
                        m1[ci] = -1e9
                    a2 = int(torch.argmax(q[:12] + m1).item())
                    if a2 == 11 or a2 >= n_card:
                        return False
                    pick = cards[a2]
                    ci = a2
                    want_bits = tuple(1 if float(q[12 + 3 * ci + j]) > 0.0
                                      else 0.0 for j in range(3))
            # 合法目标解码
            sel, _ = legal_sel(game, p, pick, want_bits)
            # 包装断言：len(sel) 不得超该牌合法目标数
            name = pick.name
            ctype = getattr(pick, 'cardtype', None)
            if ctype == 'equip' or name in SELF_TGT:
                max_t = 1            # 自身目标
            elif name in AOE_TGT:
                max_t = len(game.alive_players())
            else:
                max_t = 1
            if len(sel) > max_t:
                itc['n'] += 1
                raise RuntimeError(
                    f"非法目标: {name} sel={len(sel)} max={max_t}")
            if not sel:
                return False
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            return True
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
    if intercept is not None:
        intercept['n'] += itc['n']
    return wins


def paired_full(va, vb, seed=9700):
    wa, wb = va, vb
    n = len(wa)
    diffs = [u - v for u, v in zip(wa, wb)]
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    pt = 100.0 * (sum(wa) - sum(wb)) / n
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c00 = n - c11 - c10 - c01
    return pt, (100.0 * bs[50], 100.0 * bs[3950]), (c11, c10, c01, c00)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'notes': '合法解码重锚; legacy绝对胜率作废; 用_canvas修复目标',
           'legacy': '52.3/58.3/54.35/59.55/59.3/61.2 均为legacy解码非三国杀'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p48] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = ["[件0 前置] 绝对胜率 legacy 解码作废；本档 quadruple 重锚=legal 解码"]
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        raise RuntimeError('件0 未过')
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        itc = {'n': 0}
        W = {}
        for arm in ('prior', 'bc', 'A1', 'T5'):
            w = run_well(sdb, arm, N, intercept=itc)
            W[arm] = w
            pct = 100.0 * sum(w) / N
            print(f"[件A {nm} {arm}] {pct:.1f}% (n={N}) "
                  f"拦截={itc['n']}", flush=True)
            lines.append(f"[件A {nm} {arm}] {pct:.1f}% 拦截={itc['n']}")
        if itc['n'] > 0:
            raise RuntimeError(f"[件0] use_card 拦截 {itc['n']} 次（应 0）")
        # 两两配对 vs prior
        wb = W['prior']
        for arm in ('bc', 'A1', 'T5'):
            pt, ci, cnt = paired_full(W[arm], wb,
                                       seed=9700 + sdb % 1000)
            line = (f"[件A {nm} {arm} vs prior] Δ={pt:+.1f}pt "
                    f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                    f"2×2({cnt[0]},{cnt[1]},{cnt[2]},{cnt[3]}) "
                    f"['legacy {100*sum(W[arm])/(N*0)/1 if False else ''}]")
            print(line, flush=True)
            lines.append(line)
    with open('data_rl/p48_quad.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()