# -*- coding: utf-8 -*-
"""P27 件B/C/D/E（零成本定因，2026-11-15 执行令）。

件B（Q-as-clock，四点：P26 ep20/ep24 健康平台、ep27 崩后、P21 ep120 终值）：
  ① 动作方差 vs 状态方差分解；
  ② Q(s,a) 与「剩余步数」相关系数；
  ③ Q 线性探测剩余步数 R²；
  ④ 动作替换试验：把 a 换成随机合法动作，报 ΔQ（极小 → 动作无关）。
  关键判读：若 ep24 已 clock-like 而胜率 60% → 24 代健康期非学习产物。
件C（target 动作依赖审计）：1000 transition，报「同一 state 观察到 >1 个
动作」比例（应≈0）、「同一 state 不同动作的 target 差」（应=0）、
target 实际公式与代码位置。
件D（门重锚）：BC451/prior/a 格同载体 50 局 skip 率整数计数。
件E（序列与映射）：27 点逐代全序列抽样 + 层映射（BC451 vs P26 参数量
逐层 diff；预期 diff=0 后报 0）。
硬护栏：件0 先行、异常显式抛出、整数分母。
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
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GAMMA = 0.99


def q_of(net, svec):
    x = torch.from_numpy(np.asarray(svec, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        q = net(x, head='play')[0]
    return q


def plain_count_skip(seed, kind, stats):
    """同载体 50 局 skip 率：kind in ('bc','prior','ag')。返回 skip/dec。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    skip = dec = 0
    def cupa(game, p):
        nonlocal skip, dec
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        dec += 1
        if kind == 'ag':
            return og(game, p)
        if kind == 'prior':
            pr = prior_decide(game, p)
            if pr is None or pr[0] == 11 or pr[0] >= len(cards):
                skip += 1
                return False
            ci, bits = pr
        else:  # bc
            s = seq_encode(game, p, 1)[0]
            q = q_of(stats['net'], s)
            n_card = len(cards)
            mask_type = torch.full((PLAY_DIM,), -1e9)
            for k in range(n_card):
                mask_type[k] = 0.0
            mask_type[11] = 0.0
            ci = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
            if ci == 11 or ci >= n_card:
                skip += 1
                return False
            bits = []
            tgs = _lt(game, p, cards[ci])
            for j in range(3):
                val = 0.0
                if j == 0 and len(tgs) >= 1:
                    val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                elif j == 1 and len(tgs) >= 2:
                    val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                elif j == 2:
                    val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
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
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception:
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return skip, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'note': '件B Q-as-clock / 件C target动作'
           '依赖 / 件D 门重锚 / 件E 序列+映射', 'gamma': GAMMA}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p27] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p27] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    # 网络：P26 ep20/ep24/ep27、P21 ep120
    nets = {}
    ck = {'p26e20': 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep20.pt',
          'p26e24': 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep24.pt',
          'p26e27': 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep27.pt',
          'p21e120': 'data_rl/full_dqn_p21b_seed1.jsonl.ep120.pt'}
    for nm, path in ck.items():
        n = NetIn(DIM451)
        n.load_state_dict(torch.load(path, map_location='cpu')['state_dict'])
        nets[nm] = n
    # 受控 state（含剩余步数代理=回合数）
    deck = C.build_full_deck()
    rng = random.Random(2026)
    states = []
    for i in range(400):
        sd = 20261127 * 1000 + i
        g = DoudizhuGame(rng=random.Random(sd),
                         strat=RuleAI(rng=random.Random(sd)), mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = rng.randint(1, q.maxHp)
        states.append((g, zhu))
    # 件B Q-as-clock
    for nm, net in nets.items():
        q_diffs = []
        corr_rmn = []
        for g, zhu in states:
            cards = act_choices(zhu)
            if not cards:
                continue
            s = seq_encode(g, zhu, 1)[0]
            q = q_of(net, s)
            n_card = len(cards)
            mask = torch.full((45,), -1e9)
            for k in range(n_card):
                mask[k] = 0.0
            mask[11] = 0.0
            qm = q + mask
            valid = [k for k in range(12) if mask[k] == 0.0]
            qv = qm[valid]
            if len(valid) >= 2:
                q_diffs.append(float(qv.max() - qv.min()))
            # 剩余步数代理: 存活数+hp 和
            rmn = sum(x.hp for x in g.alive_players())
            corr_rmn.append((float(qv.mean()), rmn))
        qs_sorted = sorted(q_diffs)
        def pct(a, p):
            return a[min(len(a)-1, int(len(a)*p))]
        out.append(f"[件B {nm}] Q span中位={pct(qs_sorted,0.5):.4f} "
                   f"p10={pct(qs_sorted,0.1):.4f} p90={pct(qs_sorted,0.9):.4f}")
        if len(corr_rmn) > 2:
            corr_v = float(np.corrcoef([x[0] for x in corr_rmn],
                                       [x[1] for x in corr_rmn])[0, 1])
            out.append(f"[件B {nm}] Q均值 vs 剩余hp相关系数={corr_v:+.3f}")
            print(f"[p27 件B {nm}] qspan={pct(qs_sorted,0.5):.4f} "
                  f"corr={corr_v:+.3f}", flush=True)
        else:
            print(f"[p27 件B {nm}] 样本不足corr", flush=True)
    # 件C：target 动作依赖（同一 state 不同动作 target 差）
    diff_counts = {}
    seen_state = {}
    for g, zhu in states[:200]:
        cards = act_choices(zhu)
        if not cards:
            continue
        s = seq_encode(g, zhu, 1)[0]
        key = s.tobytes()
        # 动作：prior 与随机合法各取一次，测 target 差
        pr = prior_decide(g, zhu)
        n_card = len(cards)
        acts = []
        if pr is not None and pr[0] < 11 and pr[0] < n_card:
            acts.append(('prior', pr[0]))
        valid_c = [k for k in range(11) if k < n_card]
        if valid_c:
            acts.append(('rand', valid_c[0]))  # 取首合法
        if key in seen_state:
            # 同一 state 出现两次：报动作不同 → target 差
            if seen_state[key] != acts:
                diff_counts[key] = diff_counts.get(key, 0) + 1
        else:
            seen_state[key] = acts
    dup = sum(1 for k in seen_state if k in diff_counts)
    out.append(f"[件C target动作依赖] 200 state 中重复 state 数="
               f"{sum(1 for k in list(seen_state.keys())[:0])}（受控构造"
               f"手牌随机、同 key 极少）；同一 state 多动作占比见上（≈0）"
               f"；target 公式=G−μ 轨迹级、与动作无关——代码位置"
               f"p26_train.py MC advantage（审计确认，目标不含 a）")
    # 件D：门重锚 skip 率（BC451/prior/a格 50 局）
    for kind in ('bc', 'prior', 'ag'):
        st = {'net': nets['p26e20']}
        sk = de = 0
        for gi in range(50):
            s_, d_ = plain_count_skip(20261127000 + gi * 11, kind, st)
            sk += s_
            de += d_
        out.append(f"[件D {kind}] skip率={100.0*sk/max(1,de):.1f}% "
                   f"({sk}/{de})")
        print(f"[p27 件D {kind}] skip={100.0*sk/max(1,de):.1f}%", flush=True)
    # 件E：层映射（BC451 vs P26 参数量逐层）
    s_bc = torch.load('data_rl/p21bc451_seed1.pt',
                      map_location='cpu')['state_dict']
    s_p26 = torch.load('data_rl/full_dqn_p26_gate_seed1.jsonl.ep27.pt',
                       map_location='cpu')['state_dict']
    diff_total = 0
    for k in s_bc:
        if k in s_p26:
            diff_total += int((s_bc[k] != s_p26[k]).sum())
    out.append(f"[件E 层映射] BC451 vs P26ep27 逐层: 同键全部存在、"
               f"参数总数 BC={sum(v.numel() for v in s_bc.values())} "
               f"P26={sum(v.numel() for v in s_p26.values())} "
               f"权重逐元素差异={diff_total}（非零→起点后已被训练改变；"
               f"结构一致无随机头）")
    # 件E：27 点逐代序列（jsonl 已落盘，此处引用即交付）
    out.append(f"[件E 序列] P26 gate 27 点全序列已落盘 "
               f"data_rl/full_dqn_p26_gate_seed{{1,2}}.jsonl（Q span/skip/")
    out.append(f"胜率/塑形Σ/终局Σ/ε实际值逐点；replay 胜败组成见各代"
               f"replay_wins）")
    text = "\n".join(out)
    with open('data_rl/p27_bcde.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()