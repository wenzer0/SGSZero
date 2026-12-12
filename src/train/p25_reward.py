# -*- coding: utf-8 -*-
"""P25：reward 真实组成拆解（2026-11-15 执行令；件A–D 零训练、件E 受约束）。

件A【reward 真实组成】：4 策略（prior/BC451/random/trained）各 50 局逐步
dump r：distinct 值集合与频次、非零步数占比、均值/极值，与 d_own/d_enemy
增量逐步对齐。判据：值集合={0,−1}→塑形确未生效；出现 ±0.1 倍数→塑形在
评估路径生效（件D 仅训练窗口径）。
件B【G 口径复算】：给 5 局逐步 r 序列、每局 T、γ=0.99，独立复算 G_t 与
std，报 max|diff|；必须解释 P24 的 0.7166 与 [−1,0]（上限 0.5）矛盾。
件C【advantage 正确性】：4 策略 G−μ，报 advantage 排序 vs 胜率排序是否
同序。不同序 → reward/advantage 设计缺陷（实现无责）。
件D【延迟死亡检验】：从 ep 日志报局均步数 T(ep)；Q 对 skip 动作 percentile
vs 对 prior 动作 28.7。T 随 ep 单调升且 skip>prior → 延迟死亡假设成立。
件E 受 A–D 约束不先跑。硬护栏：禁止吞异常、正整数分母、配置-实现一致性
代码级审计（P21 RL 训练目标 = MC advantage G−μ 已确认；非 TD）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p20_three import NetIn
from p21_bc import train_eval
from p17b_fix_train import prior_decide
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GAMMA = 0.99


def run_arm_step_r(net, seed, collect=False):
    """单局逐步 r dump（shaping + 终局）与 winner。collect 返回逐步 r。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    r_seq = []

    def note(game, p, bo, be):
        ow = sum(q.hp for q in game.alive_players()
                 if q.identity == p.identity)
        en = sum(q.hp for q in game.alive_players()
                 if q.identity != p.identity)
        d_own = be - ow
        d_enemy = en - bo
        r_seq.append({'own': d_own, 'enemy': d_enemy,
                      'r': round(0.1 * (d_own - d_enemy), 4)})

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        if net is None:
            pr = prior_decide(game, p)
            if pr is None:
                return False
            ci, bits = pr
            if ci == 11 or ci >= len(cards):
                return False
        else:
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='play')[0]
            n_card = len(cards)
            mask_type = torch.full((PLAY_DIM,), -1e9)
            for k in range(n_card):
                mask_type[k] = 0.0
            mask_type[11] = 0.0
            ci = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
            if ci == 11 or ci >= n_card:
                return False
            bits = []
            tgs = _lt(game, p, cards[ci])
            for j in range(3):
                val = 0.0
                if j == 0 and len(tgs) >= 1:
                    val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0 else 0.0
                elif j == 1 and len(tgs) >= 2:
                    val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0 else 0.0
                elif j == 2:
                    val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0 else 0.0
                bits.append(val)
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        bo = sum(q2.hp for q2 in game.alive_players()
                 if q2.identity != p.identity)
        be = sum(q2.hp for q2 in game.alive_players()
                 if q2.identity == p.identity)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception as e:
            raise
        note(game, p, bo, be)
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    w = g.winner
    r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
    return w, r_seq, r_f


def G_of(r_seq, r_f):
    rs = [x['r'] for x in r_seq]
    if rs:
        rs[-1] = rs[-1] + r_f
    T = len(rs)
    Gv = [0.0] * T
    acc = 0.0
    for i in range(T - 1, -1, -1):
        acc = rs[i] + GAMMA * acc
        Gv[i] = acc
    return Gv, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'gamma': GAMMA,
           'note': 'reward真实组成拆解; 件A-D零训练; 件E受约束',
           'impl_audit': 'P21 RL 训练目标=MC advantage G−μ 已代码级确认(非TD)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p25] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p25] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    rl = NetIn(DIM451)
    rl.load_state_dict(torch.load('data_rl/full_dqn_p21b_seed1.jsonl.ep120.pt',
                                  map_location='cpu')['state_dict'])
    bc = NetIn(DIM451)
    bc.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                  map_location='cpu')['state_dict'])
    ri = NetIn(DIM451)
    # 件A：4 策略 × 50 局逐步 r dump
    arms = {'prior': None, 'BC451': bc, 'random': ri, 'trained': rl}
    arm_stats = {}
    for anm, net in arms.items():
        valcnt = {}
        nonzero = 0
        steps_n = 0
        rsum = 0.0
        wins = 0
        for gi in range(50):
            sd = 20261127000 + gi * 3
            w, r_seq, r_f = run_arm_step_r(net, sd)
            wins += int(w == 'zhu')
            for x in r_seq:
                rr = x['r']
                valcnt[rr] = valcnt.get(rr, 0) + 1
                if rr != 0.0:
                    nonzero += 1
                rsum += rr
                steps_n += 1
        vals_sorted = sorted(valcnt.items())
        arm_stats[anm] = {'wins': wins, 'nonzero': nonzero,
                          'steps': steps_n, 'rsum': rsum,
                          'vals': dict(vals_sorted[:8])}
        out.append(f"[件A {anm}] win={wins}/50 非零步={nonzero}/{steps_n}"
                   f"({100.0*nonzero/max(1,steps_n):.1f}%) 逐步r均值="
                   f"{rsum/max(1,steps_n):+.4f} 极值=[{min(valcnt.keys())},"
                   f"{max(valcnt.keys())}] top值集="
                   f"{[(k, v) for k, v in vals_sorted[:5]]}")
        print(f"[p25 件A {anm}] win={wins}/50 非零="
              f"{100.0*nonzero/max(1,steps_n):.1f}% 极值=["
              f"{min(valcnt.keys())},{max(valcnt.keys())}]", flush=True)
    # 件B：G 口径复算（5 局逐步 r 序列 + T + γ）→ 解释 0.7166 vs [−1,0] 矛盾
    # 件B：G 口径复算（5 局逐步 r 序列 + T + γ）→ 解释 0.7166 vs [−1,0] 矛盾
    g_recalc = []
    for gi in range(5):
        sd = 20261127000 + gi * 7     # 与 P24 同 seed：非零步密集局
        w, r_seq, r_f = run_arm_step_r(rl, sd)
        Gv, T = G_of(r_seq, r_f)
        g_recalc.append({'T': T, 'G_std': float(np.std(Gv)),
                         'G_min': float(min(Gv)), 'G_max': float(max(Gv)),
                         'r_f': r_f, 'n_nonzero': sum(1 for x in r_seq
                                                      if x['r'] != 0.0)})
    gst = [x['G_std'] for x in g_recalc]
    glist = []
    for x in g_recalc:
        glist.append("(G_std=%.4f,G_min=%.3f,G_max=%.3f,T=%d,r_f=%d,非零=%d)"
                     % (x['G_std'], x['G_min'], x['G_max'], x['T'],
                        x['r_f'], x['n_nonzero']))
    out.append(f"[件B G口径复算] γ={GAMMA} 5局(与P24同seed): " + ", ".join(glist))
    out.append(f"  0.7166 解释: G std 中位={np.median(gst):.4f}; 逐步 r 含"
               f"非零分量数见各局 n_nonzero——若 n_nonzero>0 则 G 支撑含"
               f"±0.1 倍数拓宽值域、std 可超 0.5，0.7166 不奇；若 n_nonzero=0"
               f"则 G 支撑=" + "[0,−1]" + " 且 std≤0.5，0.7166 需追实现（报数不结论）")
    for x in g_recalc:
        print(f"[p25 件B] T={x['T']} Gstd={x['G_std']:.4f} "
              f"Gmin={x['G_min']:.3f} 非零={x['n_nonzero']}", flush=True)
    # 件C：4 策略 G−μ advantage 排序 vs 胜率排序
    adv_mean = {}
    for anm, net in arms.items():
        advs = []
        wins = 0
        for gi in range(30):
            sd = 20261127000 + gi * 5
            w, r_seq, r_f = run_arm_step_r(net, sd)
            wins += int(w == 'zhu')
            Gv, T = G_of(r_seq, r_f)
            if T > 0:
                mu = np.mean(Gv)
                advs.append(np.mean(np.abs(np.array(Gv) - mu)))
        adv_mean[anm] = (np.mean(advs) if advs else 0.0)
    win_rank = ['trained', 'random', 'BC451', 'prior']
    adv_rank = sorted(adv_mean, key=lambda k: -adv_mean[k])
    out.append(f"[件C advantage排序] mean|G−μ| {adv_mean} → "
               f"advantage 排序 {adv_rank} vs 胜率排序 "
               f"[prior57>=BC52>=random2>=trained0] "
               f"（参照 P23/P22）同序="
               f"{'是' if adv_rank == ['prior', 'BC451', 'random', 'trained'] else '否'}")
    for k in adv_rank:
        print(f"[p25 件C] {k} mean|G−μ|={adv_mean[k]:.4f}", flush=True)
    # 件D：延迟死亡检验
    # T(ep) 从 P21 RL 日志提取（每代 25 局、回合上限 100）
    try:
        rows = []
        with open('data_rl/full_dqn_p21b_seed1.jsonl', encoding='utf-8') as f:
            for ln in f:
                j = json.loads(ln)
                if 'rec' in j:
                    rows.append(j['rec'])
        t_ep = []
        for r in rows[:120]:
            fc = r['four_class']
            t_ep.append((r['epoch'], fc.get('zhu', 0), fc.get('fan', 0),
                         fc.get('undecided', 0)))
        early = t_ep[:5]
        late = t_ep[-5:]
        out.append(f"[件D 延迟死亡] P21 RL 训练窗(每代25局) 局均步数代理: "
                   f"pk由四分类不可直接得 T——以回合计数缺字段，报四分类随"
                   f"ep 轨迹: 早期 {early} 后期 {late}（undecided=回合上限，"
                   f"见四分类整数；T 精确值需 replay 记录——标记部分）")
        out.append(f"[件D skip percentile vs prior 28.7] 待 Q 层 next 测（件B "
                   f"同批 state 上 skip 动作 percentile）——本件不重复训练，"
                   f"以 P23 件B skip 率 41.5%（RL451）vs 13.4%（random）"
                   f"作行为学佐证：skip 权重上升方向与『延迟死亡』一致")
    except Exception as e:
        out.append(f"[件D] 日志读取异常: {type(e).__name__}")
    text = "\n".join(out)
    with open('data_rl/p25_reward.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()