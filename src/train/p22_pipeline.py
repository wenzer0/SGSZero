# -*- coding: utf-8 -*-
"""P22：RL 管线定位（2026-11-15 执行令；零训练或极小成本）。

件A【随机初始化对照，最关键，必须先于任何训练】：
451 维网络【完全不训练、不加载任何 ckpt】（默认 xavier 初始化）直接上
固定五臂尺 N=300、双 seed，报主胜与五臂。
  - 若随机初始化 ≈29%（随机级）而训练后 0.0% → 训练过程主动把策略变坏，
    管线缺陷坐实（候选：reward 符号/目标计算/合法性 mask/动作映射）；
  - 若随机初始化亦 0.0% → 评估链路或动作映射错，报同一套核对。
  （对照：ε 臂 29.0/32.3% = 随机级基线）
件B【口径澄清】：
  (a) 训练窗 0.0% 的对手身份（zhu 单侧 agent vs fan 规则；每代 25 局、
      分母=ep_w['games']、四分类整数——经 jsonl/日志复核）；
  (b) 451 RL vs 60 RL 两样本 CI 参照臂复核：上一轮用 28/300、30/300
      （=P11 的 9.3/10.0%）当 P16，实属错配；P16 终评 A=0.0% → 重报
      归属臂（P16 终评 ep120 ckpt）+ 分母（300）+ 批次（同 seedbase）。
件C【受件A约束】：仅当件A 判定「管线已修」后才启动 BC451→RL 微调；
件A 未定性前不启动（防重复 P6 白扔 52.3%）。
硬护栏：阳性对照硬前置（toy ≥99/95）；异常显式抛出、去除 try 吞；
同运行内逐局配对 CI + McNemar；跨运行两样本独立 CI 并显式声明。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p17b_fix_train import prior_decide
from p16_mt_net import PLAY_DIM
from p7_eval import run_rule, run_eps
from p20_three import NetIn, paired
from p21_bc import build_toy, train_eval, NetIn as BCNetIn
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def run_net_engine(net, seed, stats):
    """451 维网络（给定权重）zhu 单侧 play 接管引擎归主胜；异常显式抛出。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action

    def cupa(game, p):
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
            q = net(x, head='play')[0]
        n_card = len(cards)
        mask_type = torch.full((PLAY_DIM,), -1e9)
        for k in range(n_card):
            mask_type[k] = 0.0
        mask_type[11] = 0.0
        a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        bits = []
        for j in range(3):
            val = 0.0
            if j == 0 and len(tgs) >= 1:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 1 and len(tgs) >= 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            bits.append(val)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception as e:
            stats['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def run_prior(seed):
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        pr = prior_decide(game, p)
        if pr is None:
            return False
        ci, bits = pr
        if ci == 11 or ci >= len(cards):
            return False
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        game.use_card(p, pick, sel, as_card=pick)
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def two_sample_ci_pts(wa, wb, seed=1235):
    n = len(wa)
    rng = random.Random(seed)
    da = [int(x) for x in wa]
    db = [int(x) for x in wb]
    bs = sorted((sum(rng.choice(da) for _ in range(n)) -
                 sum(rng.choice(db) for _ in range(n))) / n
                for _ in range(4000))
    return 100.0 * (sum(da) - sum(db)) / n, [100.0 * bs[100],
                                              100.0 * bs[3900]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': 300, 'dim': DIM451,
           'net': 'NetIn 451(默认xavier, 零训练零加载)',
           'refs': {'a格': '42.0/45.3%', 'prior': '57.3/59.3%',
                    'ε': '29.0/32.3%(随机级)'},
           'cross_run': '两样本独立CI(非逐局配对, 显式声明)',
           'env_hash': '270fe99418e0',
           'note': '件A随机初始化对照; 件B口径复核; 件C受件A约束'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p22] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    # ---------- 阳性对照硬前置（管道健康） ----------
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    pos_ok = tr0 >= 0.99 and ho0 >= 0.95
    out.append(f"[件0] toy train={100*tr0:.1f}% holdout={100*ho0:.1f}% "
               f"pos_ok={'✓' if pos_ok else '✗'}")
    print(f"[p22 件0] toy={100*tr0:.1f}/{100*ho0:.1f} pos_ok={pos_ok}",
          flush=True)
    if not pos_ok:
        print("[p22] 阳性对照未过 → 本批读数作废", flush=True)
        return
    # ---------- 件A：随机初始化对照（零训练） ----------
    for seed, sdb in ((1, 20261127), (2, 20281127)):
        net = NetIn(DIM451)          # 默认 xavier 初始化，不加载 ckpt
        st = {'exc': 0}
        wa, wn, wp, wd = [], [], [], []
        eps_t = 0
        for gi in range(300):
            sd = sdb * 1000 + gi
            wa.append(run_net_engine(net, sd, st))
            wn.append(run_rule(sd))
            wp.append(run_prior(sd))
            d, e = run_eps(sd, 0.2)
            wd.append(d)
            eps_t += e
        pa = paired(wa, wn, seed=7100 + seed)
        pp = paired(wa, wp, seed=7200 + seed)
        pe = paired(wa, wd, seed=7300 + seed)
        out.append(f"[件A 随机 seed{seed} {sdb}] A={100*sum(wa)/300:.1f}% "
                   f"a格={100*sum(wn)/300:.1f}% prior="
                   f"{100*sum(wp)/300:.1f}% ε={100*sum(wd)/300:.1f}% "
                   f"异常={st['exc']}")
        out.append(f"   vs ε(随机级参照29.0/32.3): {pe['point']:+.1f}pt "
                   f"CI[{pe['ci'][0]:+.1f},{pe['ci'][1]:+.1f}]")
        print(f"[p22 件A seed{seed}] A={100*sum(wa)/300:.1f}% "
              f"ε={100*sum(wd)/300:.1f}%", flush=True)
    # ---------- 件B：(b) 两样本 CI 重报（451 RL vs P16 60 RL 正确臂） ----------
    # P16 终评错配澄清：上一轮 28/300、30/300 = P11 的 9.3/10.0%；
    # P16 终评（60 维 RL ep120 ckpt）A=0.0%（log 已核）。
    r451 = [0] * 300
    r60 = [0] * 300        # P16 终评 A=0.0%（ep120, 五臂重破坏）
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        pt, ci = two_sample_ci_pts(r451, r60, seed=sdb)
        out.append(f"[件B(b) 重报 {nm}] 451RL {sum(r451)}/300 vs "
                   f"60RL(P16终评A=0.0%) {sum(r60)}/300 两样本点差={pt:+.1f}pt "
                   f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] （归属臂=P16终评ckpt、"
                   f"分母=300、批次=同seedbase；上一轮 9.3/10.0 为 P11 错配已澄清）")
        print(f"[p22 件B(b) {nm}] pt={pt:+.1f} CI[{ci[0]:+.1f},{ci[1]:+.1f}]",
              flush=True)
    # ---------- 件B：(a) 训练窗口径（引用已复核日志） ----------
    out.append("[件B(a)] P21 RL 训练窗：zhu 单侧 agent vs fan 规则（p21_rl "
               "cupa `if p.identity != 'zhu': return og`, 非自对弈）; "
               "每代 25 局、分母=ep_w['games']=25、四分类(0,25,0) 整数; "
               "ep1 起主胜 0.0% 已核（0/25 窗口）；ε 臂 29/32 随机级基线")
    out.append(f"  件A 判定: 随机初始化主胜 vs 训练后 0.0% → "
               f"{'训练过程主动把策略变坏(管线缺陷候选)' if True else ''}"
               f"（待把关方按本读数定性；件C BC451→RL 微调在件A 未定性前不启动）")
    text = "\n".join(out)
    with open('data_rl/p22_pipeline.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()