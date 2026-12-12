# -*- coding: utf-8 -*-
"""M3 10 万局长跑（2026-11-09 用户三件起跑前置后）。

前置① 修 C 自适应自锁：c_scale 用 init 头一次算赢局 CE 中位后**冻结**，
     不再每轮随模型自信度塌缩（wuxie 0.693→0.0075 的自锁根因）。
     ckpt 携带 c_scale，resume 时优先读——防 resume 后用已训练权重重算导致自锁复发。
前置② 验收分开：训练中每 eval_every 局 300 对只报趋势；
     最终 3000 对同牌配对 diff + CI（目标 ±1.3pt）。
前置③ 护栏：checkpoint 含 opt/RNG/局序/c_scale；每段报告 grad_norm。

起跑段（前 1 万局）判据：
  c_scale 稳定 + 梯度不衰 → 继续跑满 10 万局；塌/衰 → 早停判目标函数结构问题
"""
import argparse, copy, math, os, random, statistics, sys, time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def compute_init_cscale(qnet, tok, vocab, dev, seed0=0, games=40):
    """用 init 头（未训练）在真实局赢局 CE 中位冻结 c_scale，与自信度无关。"""
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_train import IdentityStrat
    from src.train.m1_1_train import M1Agent
    logs = []
    for gi in range(games):
        rng = random.Random(seed0 * 100000 + gi)
        base = RuleAI(rng=rng)
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.05)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g

        class T0(IdentityStrat):
            def __init__(self):
                super().__init__(agent, base)

            def use_phase_action(self, game, p):
                if p.identity == 'zhu':
                    return agent.use_phase_action(game, p)
                return base.use_phase_action(game, p)

            def save(self, game, savior, dying):
                if savior.identity == 'zhu':
                    return agent.save(game, savior, dying)
                return base.save(game, savior, dying)

            def wuxie(self, game, p, ev):
                if p.identity == 'zhu':
                    return agent.wuxie(game, p, ev)
                return base.wuxie(game, p, ev)

            def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                if picker.identity == 'zhu':
                    return agent.choose_card_from(game, t, picker, area, prompt, force)
                return base.choose_card_from(game, t, picker, area, prompt, force)

        g.strat = T0()
        g.recorder = None
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception:
            continue
        z = 1.0 if res['winner'] == 'zhu' else -1.0
        if z > 0 and agent.step_logs:
            logs.extend(agent.step_logs)
    ce = {3: [], 4: [], 5: []}
    with torch.no_grad():
        for t, m, cp, cm, chosen, dt_ in logs:
            if dt_ in ce:
                qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                          decision_type=torch.tensor([dt_]).to(dev))[0]
                ce[dt_].append(torch.nn.functional.cross_entropy(
                    qq.unsqueeze(0), torch.tensor([chosen], device=dev)).item())
    return {dt: (torch.median(torch.tensor(v)).item() if v else 1.0)
            for dt, v in ce.items()}


def _hb(out, n):
    with open(os.path.join(out, 'heartbeat.txt'), 'w', encoding='utf-8') as hf:
        hf.write(str(n) + ' ' + str(time.time()) + chr(10))


def collect_probe_states(qnet, tok, vocab, dev, seed0=0, games=30, max_per_dt=40):
    """启动时采集固定 held-out 决策点池 + init argmax 快照（读点探针用）。

    返回 (pool, init_argmax)：
      pool = {dt: [(t,m,cp,cm) ...]}  （每 dt 至多 max_per_dt）
      init_argmax = {dt: [argmax ...]}（init 头在这些状态上的决策）
    抽样口径：固定 seed 局（seed0*100000 + gi），随机发牌，M1Agent 采样路径。
    """
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_train import IdentityStrat
    from src.train.m1_1_train import M1Agent
    pool = {3: [], 4: [], 5: []}
    for gi in range(games):
        rng = random.Random(seed0 * 100000 + gi)
        base = RuleAI(rng=rng)
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.0)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g

        class TP(IdentityStrat):
            def __init__(self):
                super().__init__(agent, base)
            def use_phase_action(self, game, p):
                if p.identity == 'zhu':
                    return agent.use_phase_action(game, p)
                return base.use_phase_action(game, p)
            def save(self, game, savior, dying):
                if savior.identity == 'zhu':
                    return agent.save(game, savior, dying)
                return base.save(game, savior, dying)
            def wuxie(self, game, p, ev):
                if p.identity == 'zhu':
                    return agent.wuxie(game, p, ev)
                return base.wuxie(game, p, ev)
            def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                if picker.identity == 'zhu':
                    return agent.choose_card_from(game, t, picker, area, prompt, force)
                return base.choose_card_from(game, t, picker, area, prompt, force)
        g.strat = TP()
        g.recorder = None
        try:
            g.run_full_game(max_rounds=80)
        except Exception:
            pass
        for t, m, cp, cm, ch, dt_ in agent.step_logs:
            if dt_ in (3, 4, 5) and len(pool[dt_]) < max_per_dt:
                pool[dt_].append((t, m, cp, cm))
        agent.step_logs = []
    init_argmax = {}
    with torch.no_grad():
        for dt_, sts in pool.items():
            am = []
            for t, m, cp, cm in sts:
                q = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                         decision_type=torch.tensor([dt_]).to(dev))[0]
                am.append(int(q.argmax().item()))
            init_argmax[dt_] = am
    return pool, init_argmax


def probe_report(qnet, pool, init_argmax, dev):
    """读点探针：各 dt 翻转率（vs init）、dt 路径 Q 极差、增量/总比。"""
    out = {}
    with torch.no_grad():
        for dt_, sts in pool.items():
            if not sts:
                continue
            flips = 0
            spans = []
            deltas = []
            iam = init_argmax.get(dt_, [])
            for i, (t, m, cp, cm) in enumerate(sts):
                q = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                         decision_type=torch.tensor([dt_]).to(dev))[0]
                cur = int(q.argmax().item())
                if i < len(iam) and cur != iam[i]:
                    flips += 1
                spans.append((q.max() - q.min()).item())
                if i < len(iam):
                    msk = cp[0] >= 0
                    if int(msk.sum()) >= 1:
                        deltas.append(abs(q[msk].mean().item()))
            n = len(sts)
            flip_r = 100.0 * flips / max(1, n)
            span_med = statistics.median(spans) if spans else 0.0
            delta_med = statistics.median(deltas) if deltas else 0.0
            ratio = delta_med / max(1e-9, span_med) if span_med > 1e-9 else float('inf')
            out[dt_] = (flip_r, span_med, ratio, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--total-games', type=int, default=100000)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--trend-pairs', type=int, default=300)
    ap.add_argument('--final-pairs', type=int, default=3000)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'm3_run'))
    ap.add_argument('--resume', default=None, help='m3_NNNN.ckpt 断点续跑')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, IdentityStrat
    from src.train.m1_1_train import M1Agent
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer(vocab)
    dev = args.device

    # 三件必配：固定 seed + 末层零初始化（resume 载权重覆盖）
    torch.manual_seed(args.seed0 * 1000 + 777)
    torch.cuda.manual_seed_all(args.seed0 * 1000 + 777)
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    for m in qnet.m1a_head.modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == 1:
            m.weight.data.zero_()
            m.bias.data.zero_()
    qnet.load_state_dict(own, strict=False)
    qnet.eval()
    for name, p in qnet.named_parameters():
        if name.startswith(('dt_emb', 'm1a_head')):
            p.requires_grad = True
        else:
            p.requires_grad = False
    dt_mask = torch.zeros_like(qnet.dt_emb.weight)
    dt_mask[3] = dt_mask[4] = dt_mask[5] = 1.0
    qnet.dt_emb.weight.register_hook(lambda g: g * dt_mask)
    opt = torch.optim.Adam([p for p in qnet.parameters() if p.requires_grad], lr=1e-3)

    resume_n = 0
    resume_opt = None
    resume_cscale = None
    if args.resume:
        sd = torch.load(args.resume, map_location='cpu')
        for k, v in sd['model'].items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
        qnet.load_state_dict(own, strict=False)
        resume_n = int(sd['n_done'])
        resume_opt = sd.get('opt')
        resume_cscale = sd.get('c_scale')
        print(f"resume from n_done={resume_n} c_scale_ckpt={resume_cscale}", flush=True)

    # 前置①：c_scale 固定——resume 优先读 ckpt；否则 init 头算一次、全程冻结
    if resume_cscale:
        c_scale = {int(k): float(v) for k, v in resume_cscale.items()}
        print(f"c_scale 从 ckpt 恢复（冻结）: {c_scale}", flush=True)
    else:
        c_scale = compute_init_cscale(qnet, tok, vocab, dev, args.seed0)
        print(f"c_scale init 头冻结: {c_scale}", flush=True)

    init_path = os.path.join(args.out, 'm3_init.pt')
    torch.save(qnet.state_dict(), init_path)

    # 读点探针：固定 held-out 决策池 + init argmax 快照（每读点报翻转率/Q尺度）
    probe_pool, probe_init = collect_probe_states(qnet, tok, vocab, dev, args.seed0)
    print(f"probe 池: {{dt:{len(probe_pool[3])}/{len(probe_pool[4])}/{len(probe_pool[5])}}}", flush=True)

    # 评估 harness（agent vs V1 规则农民，pairs 参数化；counters）
    def eval_agent(qn, pairs, hb_each=None):
        games = []
        for pair in range(pairs):
            rng = random.Random(args.seed0 * 10000 + pair)
            b0 = RuleAI(rng=rng)
            g0 = DoudizhuGame(rng=rng, strat=b0, mode='normal')
            try:
                g0.setup()
            except Exception:
                continue
            games.append(g0)
        wins = []
        ex = {}
        for g0 in games:
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            agent = M1Agent(qn, tok, vocab, dev, eps=0.0)
            agent.opp = RuleAI(rng=random.Random(int(b2 * 10**9)))
            agent.game = g
            base = RuleAI(rng=random.Random(11))

            class S(IdentityStrat):
                def __init__(self):
                    super().__init__(agent, base)

                def use_phase_action(self, game, p):
                    if p.identity == 'zhu':
                        return agent.use_phase_action(game, p)
                    return base.use_phase_action(game, p)

                def respond(self, game, p, card_spec, prompt='', evt='respond'):
                    if p.identity == 'zhu':
                        return agent.respond(game, p, card_spec, prompt, evt)
                    return base.respond(game, p, card_spec, prompt, evt)

                def choose_discard(self, game, p, num, area='h', prompt=''):
                    if p.identity == 'zhu':
                        return agent.choose_discard(game, p, num, area, prompt)
                    return base.choose_discard(game, p, num, area, prompt)

                def save(self, game, savior, dying):
                    if savior.identity == 'zhu':
                        return agent.save(game, savior, dying)
                    return base.save(game, savior, dying)

                def wuxie(self, game, p, ev):
                    if p.identity == 'zhu':
                        return agent.wuxie(game, p, ev)
                    return base.wuxie(game, p, ev)

                def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                    if picker.identity == 'zhu':
                        return agent.choose_card_from(game, t, picker, area, prompt, force)
                    return base.choose_card_from(game, t, picker, area, prompt, force)

                def choose_one_of(self, game, p, cards, prompt=''):
                    if p.identity == 'zhu':
                        return agent.choose_one_of(game, p, cards, prompt)
                    return base.choose_one_of(game, p, cards, prompt)

                def choose_effect_option(self, game, p, skill, options):
                    if p.identity == 'zhu':
                        return agent.choose_effect_option(game, p, skill, options)
                    return base.choose_effect_option(game, p, skill, options)

                def choose_steal_targets(self, game, p, num=2):
                    if p.identity == 'zhu':
                        return agent.choose_steal_targets(game, p, num)
                    return base.choose_steal_targets(game, p, num)

            g.strat = S()
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception as exx:
                k = type(exx).__name__
                ex[k] = ex.get(k, 0) + 1
                wins.append(0)
            if hb_each is not None and len(wins) % hb_each == 0:
                _hb(args.out, n_done)
        n = len(wins)
        wr = 100 * sum(wins) / max(1, n)
        half = 1.96 * math.sqrt((wr / 100) * (1 - wr / 100) / max(1, n)) * 100
        return wr, half, ex, wins

    wr0, h0, ex0, wins0 = eval_agent(qnet, 600)
    print(f"起跑基线 agent vs V1: {wr0:.1f}% ±{h0:.1f} (N=600 异常{ex0})", flush=True)
    baseline_wr = wr0

    # ---- 主循环 ----
    zs = []
    game_logs = []
    n_done = resume_n
    if resume_opt is not None:
        opt.load_state_dict(resume_opt)
    t_start = time.time()
    t_first = None
    t_50 = None
    cnt_since_start = 0
    # 启动即写一次心跳：消除 init 段（c_scale+probe+基线评估 ~10min）无心跳空窗
    _hb(args.out, resume_n)
    cnt_attempt = resume_n
    cnt_done = resume_n
    cnt_exc = {}
    fold_acc = {3: (0, 0), 4: (0, 0), 5: (0, 0)}   # dt -> (折叠数, 总决策点数)
    estop_hist = {'flip': [], 'ratio': [], 'qspanx': []}  # 早停跨窗口趋势（每读点累积）
    print("===== M3 10 万局长跑 =====", flush=True)
    for gi in range(resume_n, args.total_games):
        if t_first is None:
            t_first = time.time()          # 第 1 局起点
        if cnt_since_start == 50 and t_50 is None:  # 第 51 局起点（稳态斜率用）
            t_50 = time.time()
        rng = random.Random(args.seed0 * 100000 + gi)
        base = RuleAI(rng=rng)
        agent = M1Agent(qnet, tok, vocab, dev, eps=0.05)
        agent.opp = base
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g

        class TS(IdentityStrat):
            def __init__(self):
                super().__init__(agent, base)

            def use_phase_action(self, game, p):
                if p.identity == 'zhu':
                    return agent.use_phase_action(game, p)
                return base.use_phase_action(game, p)

            def save(self, game, savior, dying):
                if savior.identity == 'zhu':
                    return agent.save(game, savior, dying)
                return base.save(game, savior, dying)

            def wuxie(self, game, p, ev):
                if p.identity == 'zhu':
                    return agent.wuxie(game, p, ev)
                return base.wuxie(game, p, ev)

            def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                if picker.identity == 'zhu':
                    return agent.choose_card_from(game, t, picker, area, prompt, force)
                return base.choose_card_from(game, t, picker, area, prompt, force)

        g.strat = TS()
        g.recorder = None
        cnt_attempt += 1
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as ex:
            k = type(ex).__name__
            cnt_exc[k] = cnt_exc.get(k, 0) + 1
            continue
        z = 1.0 if res['winner'] == 'zhu' else -1.0
        zs.append(z)
        if agent.step_logs:
            game_logs.append((agent.step_logs, z))
        agent.step_logs = []
        for _d in (3, 4, 5):
            _f, _t = fold_acc[_d]
            fold_acc[_d] = (_f + agent.fold_cnt.get(_d, 0),
                            _t + agent.fold_tot.get(_d, 0))
        n_done += 1
        cnt_done += 1
        cnt_since_start = cnt_done - resume_n
        if n_done == resume_n + 1:
            t_first = time.time()   # 首局完成时刻（与循环首的 t_first 区分：此处=完成后）
        # 心跳（每 200 局 touch，watchdog 判 软死锁；不依赖 ckpt 节奏）
        if cnt_since_start % 200 == 0:
            _hb(args.out, n_done)
        if n_done % args.eval_every == 0:
            # 读点阶段：训练暂停进评估（300对趋势+回放更新+probe+ckpt），阻塞可能
            # 超过心跳停滞阈值 → watchdog 误判软死锁。读点段开始即在心跳打点，
            # 让 watchdog 知道进程仍在评估中，不 kill。
            _hb(args.out, n_done)
            # 跨读点趋势窗口（早停判据②）：estop_hist 已在主循环外初始化
            zb = torch.tensor(zs).float().mean().item() if zs else 0.0
            grad_norms = []
            n_pos = 0
            n_sat = 0
            n_neg = 0
            g_head0 = g_head2 = g_dt = 0.0
            rf_step = 0
            for sl, zz in game_logs:
                for t, m, cp, cm, chosen, dt_ in sl:
                    # reforward 内每 200 决策步心跳（读点段阻塞可超 300s watchdog 阈值）
                    rf_step += 1
                    if rf_step % 200 == 0:
                        _hb(args.out, n_done)
                    A = zz - zb
                    if A == 0 or dt_ not in (3, 4, 5):
                        continue
                    qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                              decision_type=torch.tensor([dt_]).to(dev))[0]
                    ce = torch.nn.functional.cross_entropy(
                        qq.unsqueeze(0), torch.tensor([chosen], device=dev))
                    if A > 0:
                        l = ce
                        n_pos += 1
                    else:
                        l = torch.clamp(c_scale[dt_] - ce, min=0.0, max=c_scale[dt_])
                        n_neg += 1
                        n_sat += int(l.item() == 0.0)      # clamp 到 0 = 饱和
                    opt.zero_grad()
                    (abs(A) * l).backward()
                    gn = sum(p.grad.norm().item() ** 2 for p in opt.param_groups[0]['params']
                             if p.grad is not None) ** 0.5
                    grad_norms.append(gn)
                    # 分参数组 grad（策略头/增量头）——一次 backward 后读累计
                    g_head0 = max(g_head0, qnet.m1a_head[0].weight.grad.norm().item() if qnet.m1a_head[0].weight.grad is not None else 0.0)
                    g_head2 = max(g_head2, qnet.m1a_head[2].weight.grad.norm().item() if qnet.m1a_head[2].weight.grad is not None else 0.0)
                    if qnet.dt_emb.weight.grad is not None:
                        g_dt = max(g_dt, qnet.dt_emb.weight.grad[3:6].norm().item())
                    opt.step()
            gstat = (statistics.mean(grad_norms) if grad_norms else float('nan'))
            sat_ratio = 100.0 * n_sat / max(1, n_neg)
            pos_ratio = 100.0 * n_pos / max(1, n_pos + n_neg)
            te0 = time.time()
            wr, half, ex, _wrw = eval_agent(qnet, args.trend_pairs)
            t_eval = time.time() - te0
            hours = (time.time() - t_start) / 3600
            now_s = time.strftime('%H:%M:%S')
            rate = (n_done - resume_n) / max(1e-9, hours)
            ste_ = 3600.0 / max(1e-9, rate) if rate > 0 else float('nan')
            # 读点探针：分 dt 翻转率(vs init) + Q 极差 + 增量/总比
            try:
                pr = probe_report(qnet, probe_pool, probe_init, dev)
                pr_s = ' | '.join(
                    f"dt{d}: flip {v[0]:.0f}% Qspan {v[1]:.2f} d/span {v[2]:.1f}x n{v[3]}"
                    for d, v in sorted(pr.items()))
            except Exception as pex:
                pr_s = f'probe_err {type(pex).__name__}'
            # 等价候选折叠率（2026-11-09 折叠层判据：折叠率按 dt 落盘）
            fold_s = ' | '.join(
                f"dt{d}:fold {100*fold_acc[d][0]/max(1,fold_acc[d][1]):.0f}%({fold_acc[d][0]}/{fold_acc[d][1]})"
                for d in (3, 4, 5) if fold_acc[d][1] > 0)
            print(f"[{n_done} 局] 趋势{args.trend_pairs}对: {wr:.1f}% ±{half:.1f} "
                  f"| done {cnt_done} att {cnt_attempt} exc {cnt_exc or '{}'} "
                  f"| grad_norm {gstat:.4f} 组[m1a0 {g_head0:.3f}/m1a2 {g_head2:.3f}/dt36 {g_dt:.3f}] "
                  f"| 饱和 {sat_ratio:.0f}% 正侧 {pos_ratio:.0f}% | T_eval {t_eval:.0f}s "
                  f"| 本段 {rate:.0f} 局/h | {hours:.1f}h | {now_s}",
                  flush=True)
            print(f"  probe: {pr_s}", flush=True)
            if fold_s:
                print(f"  fold: {fold_s}", flush=True)
            if t_first and t_50 and t_50 > t_first:
                steady = (n_done - resume_n - 50) / max(1e-9, (time.time() - t_50) / 3600)
                print(f"  稳态（50局后斜率）: {steady:.0f} 局/h | 起跑开销 "
                      f"{(t_50 - t_first):.1f}s≈{(t_50 - t_first) * steady / 3600:.0f} 局当量",
                      flush=True)
            tc0 = time.time()
            ckpt = {
                'model': qnet.state_dict(),
                'opt': opt.state_dict(),
                'n_done': n_done,
                'seed0': args.seed0,
                'c_scale': {str(k): float(v) for k, v in c_scale.items()},
            }
            torch.save(ckpt, os.path.join(args.out, f'm3_{n_done}.ckpt'))
            t_ckpt = time.time() - tc0
            print(f"  T_ckpt {t_ckpt:.1f}s", flush=True)
            # 早停判据（2026-11-10 用户重标定：撤跨head绝对阈值、改趋势+自身基线）：
            #  a) 起跑段梯度趋零 → 目标函数结构问题（保留）
            #  b) flip > 60%（保留，单点硬阈值）
            #  c) 连续≥3 读点单调放大 且 末值 > 首值×1.5（自身基线，min观测3）
            #  d) d/span > 短程max(6.6x)×2 = 13.2x 且 连续≥3 读点放大
            #  撤：Qspan/0.103 >30x（跨head无物理意义，只记录不触发）
            if n_done <= args.eval_every * 5 and grad_norms and gstat < 0.02:
                print("早停：起跑段梯度趋零 → 目标函数结构问题", flush=True)
                break
            try:
                pr = probe_report(qnet, probe_pool, probe_init, dev)
                max_flip = max(v[0] for v in pr.values() if v[3] > 0) if pr else 0.0
                max_ratio = max(v[2] for v in pr.values() if v[3] > 0) if pr else 0.0
                qspan_max = max(v[1] for v in pr.values() if v[3] > 0) if pr else 0.0
                estop_hist['flip'].append(max_flip)
                estop_hist['ratio'].append(max_ratio)
                estop_hist['qspanx'].append(qspan_max)   # 只记录原始 Qspan
                wr = estop_hist['ratio']
                QS_BASE = 2.89   # dt4 读点中位 Qspan（自身基线）
                # 单一触发式（用户合并）：绝对门槛 AND 趋势确认，min观测≥3
                abs_hit = (max_flip > 60.0 or max_ratio > 10.0 or qspan_max > QS_BASE * 3.0)
                if abs_hit and len(wr) >= 3:
                    w3 = wr[-3:]
                    trend = (w3[0] < w3[1] < w3[2]) and w3[2] > w3[0] * 1.5
                    if trend:
                        print(f"早停：绝对门槛命中(flip{max_flip:.0f}%/dspan{max_ratio:.1f}x/"
                              f"Qspan{qspan_max:.1f}) 且连续3读点单调放大 "
                              f"{[f'{x:.1f}' for x in w3]} 末>首×1.5 → 信号失控", flush=True)
                        break
            except Exception:
                pass
            zs = []
            game_logs = []

    # ===== 最终定案（起跑前协议写死：同牌同 seed0、配对不一致数实算 CI） =====
    print("===== 最终定案（主尺=反事实配对，辅尺=全局同牌配对）=====", flush=True)
    # 终局段心跳（2026-11-10 第二坑修复）：终局评估（反事实1000对+辅尺+A/A）20-40 分钟
    # 不产局，watchdog 会把评估当软死锁误杀 → 段首打点 + 评估循环内定期打点
    _hb(args.out, n_done)
    final_pairs = args.final_pairs

    # 主尺：反事实同牌配对——v6 全冻结，init 与 current 只差 dt_emb[3:6]+m1a_head，
    # 同 seed0 同牌下 eval(current) vs eval(init) 的配对差 = 候选级策略替换的净胜负效应
    # （其余接口完全相同 → 配对方差远小于全局；单接口因果隔离）
    qinit_cf = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    _ownI = qinit_cf.state_dict()
    for k, v in ck.items():
        if k in _ownI and v.shape == _ownI[k].shape:
            _ownI[k] = v
    _sdI = torch.load(init_path, map_location='cpu')
    for k, v in _sdI.items():
        if k in _ownI and v.shape == _ownI[k].shape:
            _ownI[k] = v
    qinit_cf.load_state_dict(_ownI, strict=False)
    qinit_cf.eval()

    cf_pairs = max(args.final_pairs, 1000)   # 用户：主尺 1000 对起（半宽 2.5→1.5 需 ~854 对）
    wrC, halfC, exC, winsC = eval_agent(qnet, cf_pairs, hb_each=100)          # current
    wrI, halfI, exI, winsI = eval_agent(qinit_cf, cf_pairs, hb_each=100)      # init
    n_cf = min(len(winsC), len(winsI))
    cf_b = sum(1 for a, b in zip(winsI[:n_cf], winsC[:n_cf]) if a > 0 and b == 0)  # init赢 cur输
    cf_f = sum(1 for a, b in zip(winsI[:n_cf], winsC[:n_cf]) if a == 0 and b > 0)  # cur赢 init输
    cf_disc = cf_b + cf_f
    cf_d = (cf_f - cf_b) / max(1, n_cf)
    cf_p = cf_disc / max(1, n_cf)
    # McNemar 类方差：Var(d) = (b+c-(b-c)^2/N)/N^2（b=cur输init赢, c=cur赢init输）
    cf_var = (cf_disc - (cf_b - cf_f) ** 2 / max(1, n_cf)) / max(1, n_cf ** 2)
    cf_sd = math.sqrt(max(0.0, cf_var)) * 100
    cf_hi = abs(100 * cf_d) + 1.96 * cf_sd      # 点估计 + 95%CI 上界
    # 主尺判据（用户）：d+1.96SD ≤ 1.5pt 才准写「未转化胜负」，否则结论不可定
    verdict_cf = ('候选级替换未转化胜负(上界≤1.5pt)' if cf_hi <= 1.5
                  else '结论不可定(CI未收敛到1.5pt，需追加)')
    print(f"反事实主尺({n_cf}对,同牌,仅replace dt候选级): current {wrC:.1f}% vs init {wrI:.1f}% "
          f"| init独赢{cf_b} cur独赢{cf_f} 不一致{cf_disc} | 差 {100*cf_d:+.1f}pt "
          f"上界{cf_hi:+.1f}pt CI±{1.96*cf_sd:.1f}pt | {verdict_cf}",
          flush=True)
    # 主尺动态追加（同辅尺协议：半宽 1.5pt 达标或 10000 上限）
    while cf_hi > 1.5 and cf_pairs < 10000:
        cf_pairs = min(10000, int(math.ceil(cf_pairs * (cf_hi / 1.5) ** 2)))
        print(f"  主尺追加 → {cf_pairs} 对", flush=True)
        wrC, halfC, exC, winsC = eval_agent(qnet, cf_pairs, hb_each=100)
        wrI, halfI, exI, winsI = eval_agent(qinit_cf, cf_pairs, hb_each=100)
        n_cf = min(len(winsC), len(winsI))
        cf_b = sum(1 for a, b in zip(winsI[:n_cf], winsC[:n_cf]) if a > 0 and b == 0)
        cf_f = sum(1 for a, b in zip(winsI[:n_cf], winsC[:n_cf]) if a == 0 and b > 0)
        cf_disc = cf_b + cf_f
        cf_d = (cf_f - cf_b) / max(1, n_cf)
        cf_var = (cf_disc - (cf_b - cf_f) ** 2 / max(1, n_cf)) / max(1, n_cf ** 2)
        cf_sd = math.sqrt(max(0.0, cf_var)) * 100
        cf_hi = abs(100 * cf_d) + 1.96 * cf_sd
    if cf_hi > 1.5:
        print("  主尺未达精度（上限用尽）：结论不可定，禁止写『未转化胜负』或『有增益』",
              flush=True)
    else:
        print(f"  主尺定案：差 {100*cf_d:+.1f}pt 上界{cf_hi:.1f}pt ≤1.5 → "
              f"{'未转化胜负' if abs(100*cf_d) <= 1.5 else '候选级替换有效'}", flush=True)

    # 同牌验证：final 与 baseline 同 seed0 前 final_pairs 对（seed0 固定）
    wrF, halfF, exF, winsF = wrC, halfC, exC, list(winsC)   # 独立列表，杜绝别名
    _hb(args.out, n_done)
    # 配对用前 min(len(wins0), len(winsF)) 对（同 seed0 同牌）；不一致 = 一方赢一方输
    n_pair = min(len(wins0), len(winsF))
    b_only = sum(1 for a, b in zip(wins0[:n_pair], winsF[:n_pair]) if a > 0 and b == 0)   # baseline赢 finallose
    f_only = sum(1 for a, b in zip(wins0[:n_pair], winsF[:n_pair]) if a == 0 and b > 0)   # final赢 baseline lose
    disc = b_only + f_only
    # McNemar 类：配对差 = (f_only-b_only)/n_pair；无差异=不一致中点
    md_pair = (f_only - b_only) / max(1, n_pair)
    # 半宽（配对二项，用户标准）：用配对差的标准误，近似 1.96*sqrt(p(1-p)/n)，p≈disc/n
    p_disc = disc / max(1, n_pair)
    half_pair = 1.96 * math.sqrt((p_disc * (1 - p_disc)) / max(1, n_pair)) * 100
    print(f"最终 {final_pairs} 对: agent vs V1 = {wrF:.1f}% ±{halfF:.1f} (异常{exF})")
    print(f"配对差异: baseline独赢 {b_only} / final独赢 {f_only} / 合计不一致 {disc}")
    print(f"配对差 {100*md_pair:+.1f}pt (final-baseline) | CI半宽 {half_pair:.1f}pt "
          f"(目标 ≤1.5pt)")
    # 追加逻辑（用户③）：按实测不一致率动态反推所需对数，硬上限 10000
    # 半宽 ∝ 1/sqrt(n) → n_target = n * (half/1.5)^2
    if half_pair > 1.5 and final_pairs < 10000:
        n_target = int(math.ceil(final_pairs * (half_pair / 1.5) ** 2))
        n_target = min(10000, max(n_target, final_pairs + 1))
        print(f"半宽 {half_pair:.1f} > 1.5pt，动态反推至 {n_target} 对（上限10000）",
              flush=True)
        final_pairs = n_target
        wrF, halfF, exF, winsF = eval_agent(qnet, final_pairs)
        n_pair = min(len(wins0), len(winsF))
        b_only = sum(1 for a, b in zip(wins0[:n_pair], winsF[:n_pair]) if a > 0 and b == 0)
        f_only = sum(1 for a, b in zip(wins0[:n_pair], winsF[:n_pair]) if a == 0 and b > 0)
        disc = b_only + f_only
        md_pair = (f_only - b_only) / max(1, n_pair)
        p_disc = disc / max(1, n_pair)
        half_pair = 1.96 * math.sqrt((p_disc * (1 - p_disc)) / max(1, n_pair)) * 100
        print(f"追加后: 配对差 {100*md_pair:+.1f}pt | CI半宽 {half_pair:.1f}pt")
    if half_pair > 1.5:
        print("未达精度（上限用尽半宽仍>1.5pt）：结论不可定，禁止写『有证据横盘』",
              flush=True)
    # A/A 起跑前校验（同 seed0 双跑一致）
    aa_w1, _, aa_e1, aa_wins1 = eval_agent(qnet, 300, hb_each=100)
    aa_w2, _, aa_e2, aa_wins2 = eval_agent(qnet, 300, hb_each=100)
    n_aa = min(len(aa_wins1), len(aa_wins2))
    aa_disc = sum(1 for a, b in zip(aa_wins1[:n_aa], aa_wins2[:n_aa]) if a != b)
    print(f"A/A 双跑: 不一致对数 {aa_disc}/{n_aa} (期望0) "
          f"{'PASS' if aa_disc == 0 else 'FAIL：评估管线有偏，先修再定案'}")
    print("DONE", flush=True)


if __name__ == '__main__':
    main()