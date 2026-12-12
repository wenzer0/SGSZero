# -*- coding: utf-8 -*-
"""P17B 同档修正终评（2026-11-15 执行令判据 8 + 硬前置 7）。

臂：A = 先验+残差（最终 ckpt，boost=0 即终值——训练完成 boost 退火到 0，
     与训练末期同构）；Abl = 先验消融（关掉先验、只留残差网络；同一 ckpt
     boost=0，即 A 与 Abl 在 boost=0 时结构相同——用 boost 全程 0 的
     combine 保证「关先验」语义）；Prior = prior_decide 单独回放；
     原生 = a 格原生；D = ε（本运行内重采）。
判据写死：
  ① 一级 = 超越【prior 基线 57.3/59.3%】配对 CI 下界>0（不再是 a 格 42%）；
  ② 主判据 = vs ε 配对差 CI 下界转正（与消融臂并列报）；
  ③ 学习成分判据 = A 显著优于 Prior（CI 下界>0）且 Abl 显著弱于 A
     （即 Abl−A CI 上界<0）——两条同时成立才把正读数归因给学习；任一
     不成立 → 正读数一律归属先验。
  诊断量：逐代残差使用率/argmax 翻转率/先验覆盖率/boost 实际值（jsonl 已有）；
  先验等价性校验 = Prior 单独回放 vs a 格原生逐局配对点差 CI
  （明确两者是不同策略实体及差值，不预设结论）。
零训练、复用已落盘 ckpt；异常显式抛出；同批逐局配对。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p16_mt_net import FullBCMT, PLAY_DIM
from p17b_fix_train import prior_decide, combine
from p7_eval import run_rule, run_eps, paired, mcnemar_p
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def run_arm(ckpt, seed, use_prior, boost, stats):
    """A 臂：use_prior=True → 先验+残差；False → 消融（关先验）。"""
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = FullBCMT(60)
    net.load_state_dict(sd)
    net.eval()
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    local = {'resid': 0, 'dec': 0, 'exc': 0}

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        s = state60(game, p)
        prior = prior_decide(game, p) if use_prior else None
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='play')[0]
        a_type, bits, used = combine(q, prior, len(cards), game, p, boost)
        local['dec'] += 1
        local['resid'] += used
        if a_type == 11 or a_type >= len(cards):
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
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
            local['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    stats['exc'] += local['exc']
    stats['resid'] += local['resid']
    stats['dec'] += local['dec']
    return int(g.winner == 'zhu'), stats


def run_prior_only(seed):
    """Prior 单独回放：纯 prior_decide 解码执行（同一消费端）。"""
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
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception as e:
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N, 'ckpt': args.ckpt,
           'boosts': {'先验+残差': 0.0, '消融': 0.0,
                      'prior单独': '无网络'},
           'judge1': '超越Prior基线57.3/59.3% CI下界>0',
           'judge3': '学习成分: A>Prior 且 Abl<A',
           'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    if args.dry_run:
        print(f"[p17bfix_eval] cfg={cfg_hash}")
        return
    wa, wabl, wp, wnat, wd = [], [], [], [], []
    stats_a = {'resid': 0, 'dec': 0, 'exc': 0}
    stats_abl = {'resid': 0, 'dec': 0, 'exc': 0}
    eps_t = 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        a, stats_a = run_arm(args.ckpt, seed, True, 0.0, stats_a)
        b, stats_abl = run_arm(args.ckpt, seed, False, 0.0, stats_abl)
        wa.append(a)
        wabl.append(b)
        wp.append(run_prior_only(seed))
        wnat.append(run_rule(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    p1 = paired(wa, wp, seed=6565)      # 一级：A vs Prior
    pm = paired(wa, wd, seed=6666)      # 主判据：A vs ε
    p3a = paired(wa, wabl, seed=6767)   # 学习成分：A vs Abl
    p3b = paired(wabl, wp, seed=6868)   # 学习成分附加：Abl vs Prior
    peq = paired(wp, wnat, seed=6969)   # 先验等价性：Prior vs a格原生
    out = []
    out.append(f"[P17BFIX 终评] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    out.append(f"  A={100.0*sum(wa)/args.N:.1f}% Abl={100.0*sum(wabl)/args.N:.1f}% "
               f"Prior={100.0*sum(wp)/args.N:.1f}% 原生={100.0*sum(wnat)/args.N:.1f}% "
               f"ε={100.0*sum(wd)/args.N:.1f}%")
    out.append(f"  ①一级 A vs Prior(基线): {p1['point']:+.1f}pt "
               f"CI[{p1['ci'][0]:+.1f},{p1['ci'][1]:+.1f}] "
               f"2×2(AA={p1['cnt'][0]},AB={p1['cnt'][1]},BA={p1['cnt'][2]},"
               f"BB={p1['cnt'][3]}) McNemar={p1['mcnemar']:.3e} "
               f"| 超越(CI下界>0)={'是' if p1['ci'][0] > 0 else '否'}")
    out.append(f"  ②主判据 A vs ε: {pm['point']:+.1f}pt "
               f"CI[{pm['ci'][0]:+.1f},{pm['ci'][1]:+.1f}] "
               f"2×2(AA={pm['cnt'][0]},AB={pm['cnt'][1]},BA={pm['cnt'][2]},"
               f"BB={pm['cnt'][3]}) McNemar={pm['mcnemar']:.3e} "
               f"| CI下界>0={'是' if pm['ci'][0] > 0 else '否'} ε扰动={eps_t}")
    out.append(f"  ③学习成分 A vs Abl: {p3a['point']:+.1f}pt "
               f"CI[{p3a['ci'][0]:+.1f},{p3a['ci'][1]:+.1f}] "
               f"McNemar={p3a['mcnemar']:.3e} "
               f"| A显著优于Abl(CI下界>0)={'是' if p3a['ci'][0] > 0 else '否'}")
    out.append(f"     附加 Abl vs Prior: {p3b['point']:+.1f}pt "
               f"CI[{p3b['ci'][0]:+.1f},{p3b['ci'][1]:+.1f}]")
    learning = p1['ci'][0] > 0 and p3a['ci'][0] > 0
    out.append(f"  学习成分判据(两条同时成立) = {learning}")
    if not learning:
        out.append(f"  → 正读数(如有)一律归属先验，不写成学习成果")
    out.append(f"  先验等价性 Prior vs a格原生: {peq['point']:+.1f}pt "
               f"CI[{peq['ci'][0]:+.1f},{peq['ci'][1]:+.1f}] "
               f"2×2(AA={peq['cnt'][0]},AB={peq['cnt'][1]},"
               f"BA={peq['cnt'][2]},BB={peq['cnt'][3]}) "
               f"McNemar={peq['mcnemar']:.3e} (不同策略实体、不预设结论)")
    out.append(f"  诊断: A残差使用率="
               f"{100.0*stats_a['resid']/max(1,stats_a['dec']):.1f}% "
               f"Abl残差使用率="
               f"{100.0*stats_abl['resid']/max(1,stats_abl['dec']):.1f}% "
               f"异常={stats_a['exc']+stats_abl['exc']}")
    text = "\n".join(out)
    with open(f'data_rl/p17bfix_eval_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()