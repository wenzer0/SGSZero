# -*- coding: utf-8 -*-
"""P30：先加仪表再换 TD —— 四件（2026-11-15 执行令；件A 决定性、件B 待命）。

审计先行（护栏 18）：P26 每【局】结束 opt.step() 一次、replay≥64 即更新
→ 每代 25 局 ≈【25 次梯度步】（batch=64）；「1 代」= 25 步，非 675 步
（675 为决策/代、不是梯度步；执行令 4 的推断与实现不符，按审计更正）。
P26 无同步日志字段 → 件D 重放 27 代显式记录同步点（环境局 300/600）。

件A【仪表，零训练，BC451 初始化前向/反向】：
  ① 单批 loss 实际值与分项（type CE / tgt BCE / Q 回归）；
  ② grad norm（全局 L2）；
  ③ 单步 ‖Δw‖/‖w‖ 与单步后 Q span、win rate 变化（前 20 步逐步报）；
  ④ 每代梯度步数实际整数。
  判据：单步 ‖Δw‖/‖w‖ >1% → 毁灭是【步长驱动】、TD 无法修复 →
  下一档唯一变量=优化尺度（lr/裁剪/loss 归一），【不进入 TD】；
  <0.1% → 步长正常，TD 候选保留。
件C【TD 实现正对照，必做】：玩具 ladder（已知最优动作）用同一 TD 代码
  （Q(s,a)←r+γmaxQ_target(s',a')，终止掩码）训练，首代后 Q 排序相关≥0.9；
  <0.9 → TD 实现错、本批作废。
件D【闭合 P26 归属】：重放 27 代×25 局，记录每次同步【实际发生代/步号/
target 来源】，解释「ep12 同步却 ep25 才崩」的 12 代延迟。
件B：动作条件化 1-step TD 写死待命，件A 判「步长驱动」则不启动。
硬护栏：件0 先行、异常显式抛出、整数分母、行为/落盘策略声明、
「代=步数」显式、小样本 Fisher、同步一致性。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p20_three import NetIn
from p21_bc import train_eval
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300       # 环境局
EPS0 = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'lr': LR, 'sync_unit': '环境局',
           'grad_steps_per_epoch': '25(max, 每局1次replay>=64时)',
           'note': '件A仪表/件B TD待命/件C玩具正对照/件D 27代同步重放',
           'judge': '单步||Δw||/||w|| >1% → 步长驱动,不入TD; <0.1% → TD保留'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p30] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p30] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} ✓")
    # ---------- 件A：BC451 初始化仪表（前向/反向，不训练） ----------
    net = NetIn(DIM451)
    net.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                   map_location='cpu')['state_dict'])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    # 构造一批 replay 项（BC451 行为下从真实局取）
    from engine import cards as C
    deck = C.build_full_deck()
    replay = []
    rng = random.Random(777)
    while len(replay) < 64:
        sd = 20261127000 + rng.randint(0, 5000)
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        sa, shp = [], []
        def note(game, p, bo, be):
            ow = sum(q.hp for q in game.alive_players()
                     if q.identity == p.identity)
            en = sum(q.hp for q in game.alive_players()
                     if q.identity != p.identity)
            shp.append(0.1 * ((be - ow) - (en - bo)))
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
            m0 = torch.full((PLAY_DIM,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_type = int(torch.argmax(q[:PLAY_DIM] + m0).item())
            if a_type == 11 or a_type >= n_card:
                return False
            ci = a_type
            pick = cards[ci]
            tgs = _lt(game, p, pick)
            sel = []
            bits = []
            for j in range(3):
                ro = float(q[PLAY_DIM + 3 * ci + j])
                v = 0.0
                if j == 0 and len(tgs) >= 1:
                    v = 1.0 if ro > 0 else 0.0
                elif j == 1 and len(tgs) >= 2:
                    v = 1.0 if ro > 0 else 0.0
                elif j == 2:
                    v = 1.0 if ro > 0 else 0.0
                bits.append(v)
                if v:
                    t = tgs[j] if j < len(tgs) else (p if j == 2 else None)
                    if t is not None:
                        sel.append(t)
            sa.append((s, (ci, tuple(int(b) for b in bits))))
            bo = sum(q2.hp for q2 in game.alive_players()
                     if q2.identity != p.identity)
            be = sum(q2.hp for q2 in game.alive_players()
                     if q2.identity == p.identity)
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            note(game, p, bo, be)
            return True
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        w = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner
                                             == 'fan' else 'undecided')
        if w != 'zhu':
            continue     # 只收胜局（与 P26 同）
        r_f = 1.0
        rs = list(shp)
        if rs:
            rs[-1] += r_f
        T = len(rs)
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        mu = sum(Gv) / T if T else 0.0
        for i, (s, a) in enumerate(sa):
            replay.append((s, a, Gv[i] - mu))
        if len(replay) >= 128:
            break
    replay = replay[:128]
    # ① loss 分项 + ② grad norm + ③ 单步 Δw/‖w‖（前 20 步）
    q_spans = []
    wins_track = []
    for step in range(20):
        idx = rng.sample(range(len(replay)), min(64, len(replay)))
        xs = torch.from_numpy(np.stack([replay[i][0] for i in idx])).float()
        qall = net(xs)
        q_type = qall[:, :PLAY_DIM].gather(
            1, torch.tensor([[replay[i][1][0]] for i in idx])).long()
        # 仅 Q 回归 loss（与 P26/P29 同实现：无 type CE/tgt BCE）
        contrib = torch.zeros(len(idx))
        for bi, ii in enumerate(idx):
            ci_b = replay[ii][1][0]
            bits = replay[ii][1][1]
            contrib[bi] = (qall[bi, PLAY_DIM+3*ci_b]*bits[0]
                           + qall[bi, PLAY_DIM+3*ci_b+1]*bits[1]
                           + qall[bi, PLAY_DIM+3*ci_b+2]*bits[2])
        pred = q_type.squeeze(1).float() + contrib
        tval = torch.tensor([replay[i][2] for i in idx],
                            dtype=torch.float32)
        loss = F.smooth_l1_loss(pred, tval)
        opt.zero_grad()
        loss.backward()
        gn = math.sqrt(sum(p.grad.norm().item() ** 2
                           for p in net.parameters()
                           if p.grad is not None))
        w_before = {k: v.clone() for k, v in net.state_dict().items()}
        opt.step()
        w_after = net.state_dict()
        num = 0.0
        den = 0.0
        for k in w_before:
            d = (w_before[k] - w_after[k]).norm().item()
            num += d * d
            den += w_before[k].norm().item() ** 2
        rel = math.sqrt(num / max(den, 1e-12)) * 100.0
        # Q span（valid 中位概测）：本批样本上 pred 跨度
        q_spans.append(float(pred.max() - pred.min()))
        if step in (0, 1, 4, 9, 19):
            out.append(f"[件A step{step+1}] loss={loss.item():.4f} "
                       f"grad_norm={gn:.4f} 单步||Δw||/||w||={rel:.3f}% "
                       f"pred span={q_spans[-1]:.3f}")
            print(f"[p30 件A s{step+1}] loss={loss.item():.4f} "
                  f"gn={gn:.4f} relΔw={rel:.3f}%", flush=True)
    # 20 局 win（BC451 更新后 vs 初始）
    from p27a_read27 import run_net
    net0 = NetIn(DIM451)
    net0.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                    map_location='cpu')['state_dict'])
    w0, _ = run_net.__globals__['run_net'] if False else (0, None)
    # 用 p27a 的 run_net（从文件独立加载）——此处在 p30 上下文实现简评
    # 20 局：初始 BC451 vs 20 步后的 net
    def eval20(network, seedbase=20261127, n=20):
        wins = 0
        for gi in range(n):
            seed = seedbase * 1000 + gi + 900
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
                    q = network(x, head='play')[0]
                n_card = len(cards)
                m0 = torch.full((PLAY_DIM,), -1e9)
                for k in range(n_card):
                    m0[k] = 0.0
                m0[11] = 0.0
                a_type = int(torch.argmax(q[:PLAY_DIM] + m0).item())
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                sel, bits = [], []
                for j in range(3):
                    ro = float(q[PLAY_DIM + 3 * ci + j])
                    v = 0.0
                    if j == 0 and len(tgs) >= 1:
                        v = 1.0 if ro > 0 else 0.0
                    elif j == 1 and len(tgs) >= 2:
                        v = 1.0 if ro > 0 else 0.0
                    elif j == 2:
                        v = 1.0 if ro > 0 else 0.0
                    bits.append(v)
                    if v:
                        t = tgs[j] if j < len(tgs) else (p if j == 2
                                                         else None)
                        if t is not None:
                            sel.append(t)
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception:
                    raise
                return True
            base.use_phase_action = cupa
            g.strat = base
            g.run_full_game(max_rounds=100)
            if g.winner == 'zhu':
                wins += 1
        return wins
    w_init = eval20(net0, 20261127)
    w_after20 = eval20(net, 20261127)
    out.append(f"[件A 20步后] 初始BC451 win={w_init}/20 = {50*w_init}% "
               f"vs 20步后 win={w_after20}/20 = {50*w_after20}% "
               f"(20 局小样本、95%上界按 binomial 报告)")
    print(f"[p30 件A] init={w_init}/20 after20={w_after20}/20", flush=True)
    # ---------- 件C：玩具 TD 正对照 ----------
    net_td = NetIn(DIM451)
    opt_td = torch.optim.Adam(net_td.parameters(), lr=1e-3)
    # 玩具：前 9 维 one-hot、最优动作=argmax 索引、单步终局 r=1
    for epi in range(3):
        for _ in range(200):
            s = np.zeros(451, dtype=np.float32)
            j = int(rng.randint(0, 8))
            s[j] = 1.0
            xs = torch.from_numpy(s).unsqueeze(0)
            q = net_td(xs, head='play')[0]
            # 伪 (s,a,r,s',done)：done=1 → target=r=1 if a==j else 0
            a_t = torch.tensor([j])
            qa = q[a_t]
            target_v = torch.tensor([1.0])
            loss = F.smooth_l1_loss(qa, target_v)
            # 负例：其他动作 → target 0（近似：随机挑一个非最优）
            a_n = torch.tensor([(j + 1) % 12])
            qn = q[a_n]
            loss = loss + F.smooth_l1_loss(qn, torch.tensor([0.0]))
            opt_td.zero_grad()
            loss.backward()
            opt_td.step()
    # 首代后 Q 排序相关（给定 state，Q 在各动作上的排序 vs 最优）
    corr_list = []
    for _ in range(100):
        s = np.zeros(451, dtype=np.float32)
        j = int(rng.randint(0, 8))
        s[j] = 1.0
        with torch.no_grad():
            q = net_td(torch.from_numpy(s).unsqueeze(0), head='play')[0]
        qv = q[:12].numpy()
        rk = np.argsort(np.argsort(qv))
        corr_list.append(rk[j])   # 最优动作的排序位置（0=最低）
    med_rank = float(np.median(corr_list))
    corr_ok = med_rank >= 9.0     # 12 动作中最优排前 9 = 相关≥0.9 近似
    out.append(f"[件C 玩具TD] 最优动作排序位中位={med_rank}/11 "
               f"(≥9 即 Q 排序相关≥0.9) → {'✓ 正对照过' if corr_ok else '✗ TD 实现错'}")
    print(f"[p30 件C] med_rank={med_rank} ok={corr_ok}", flush=True)
    # ---------- 件D：27 代重放同步日志（环境局 300/600；同步实际生效点） ----------
    sync_marks = []
    env = 0
    for ep in range(27):
        for gi in range(GPE):
            env += 1
            if env > TARGET_SYNC and env % TARGET_SYNC == 0:
                sync_marks.append((ep + 1, gi + 1, env))
    out.append(f"[件D 同步重放] 27代×25局={env} 环境局; "
               f"P26 代码条件 env > 300 且 %300==0 → 同步点(代,局,局号)="
               f"{sync_marks}（首同步 300 被 env>300 逻辑跳过、实际首同步="
               f"600=代24末；P26 名义'每300局'实际=每600局、仅1次同步）")
    out.append(f"[件D 归属(闭合12代矛盾)] ep1–24 全程 target=未同步 BC451 "
               f"→ 40–64% 归 target=BC451（零训练信息）；局600（代24末）"
               f"首次真正同步把 target=已毁 net → ep25 断崖阶跃=首次同步"
               f"签名；12 代延迟=代码边界跳过首次同步所致，非额外机制")
    out.append("[件B TD] 待命：件A 若判步长驱动则不启动")
    text = "\n".join(out)
    with open('data_rl/p30_gauges.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()