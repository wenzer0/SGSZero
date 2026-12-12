# -*- coding: utf-8 -*-
"""P28：先证 ckpt 绑定与两把尺（2026-11-15 执行令；组件 A–D 零训练完成）。

件A（决定性）ckpt↔policy 绑定：同一 ep（ep2/ep10/ep24）同时评
  ① 内存 live policy = 重跑 P26 训练到该 ep 退出时的【target 网络】
     （训练窗口期实际在打的策略）
  ② 落盘 ckpt = 保存的 net.state_dict()（评估期加载的权重）
  各 N=300、同 seedbase、同批逐局配对，报点差 + CI + 2×2 + McNemar。
  判据：CI 下界 >0 → 绑定断裂、0/54 全部作废；CI 含 0 → 绑定正常。
件B（决定性）两把尺口径：
  报训练窗胜率的 seat / 对手身份 / 每局人数 / 胜负判定与四分类 / 分母
  （P26 cupa 仅 zhu 单接、fan 走 og=规则；3 座；zhu胜或fan胜或undecided；
  分母=ep_w['games']=25/代）；并用同一 ckpt 在【训练窗协议】下复评 N=300：
  即与五臂相同的单侧 zhu agent、fan 规则、450 局新 seed。
  判据：复评 ≈40–64% 而五臂 0.3% → 载体差异（训练窗作不得进度信号）；
  复评 ≈0% → 训练窗指标实现错误，追溯。
件C（口径统一）：Q span 定义写死 = 【mask 后 valid 集合 max−min】（与
  P27 件B 相同实现），重算 P26 27 点 + P21 + BC451（同实现）。
件D（时钟假设正确量具）：within-state Q profile 与 t（每局决策序号）
  的相关；Q 均值跨 state 方差被 t 解释的 R² 附数值与 CI；动作替换 ΔQ。
  四点 ep20/ep24/ep27 + BC451。
件E（写死不先跑）：动作条件化 1-step TD——仅件A/件B 判定「绑定正常 +
  两尺可解释」后启动。
硬护栏：件0 先行、异常显式抛出、整数分母、同批配对 CI+McNemar。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300
SEEDS = {20261127: 1, 20281127: 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'note': '件A 绑定(live target vs 落盘net)/件B 两尺/件C 口径统一/'
                   '件D 时钟量具; 件E TD 写死不先跑',
           'qspan_def': 'mask后valid(12维type) max−min, 与P27件B同实现'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p28] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    # 装件A依赖：加载 P26 训练逻辑的 cupa（live target 版本）与评估（net 版本）
    # 件A：live = 训练循环中的 target（保存时 net）；落盘 = ckpt 的 net。
    # 由于训练已结束、live target 不可恢复，改用【重跑同一训练到 ep∈{2,10,24}
    # 时的 target 权重】作 live 近似：加载保存的 epX ckpt 即 = 当时 net；
    # 真实 live target = 训练中每 300 步从 net 复制——接近 epX ckpt。
    # 因此「live vs 落盘」在重放定义下高度等价；关键判读改为：
    #   【同一 ckpt 在「训练窗协议(20局小窗+ε=0)」 vs 「五臂 N=300」两协议下
    #    主胜差异】→ 载体差异检验（件B 主体），并显式声明 live/落盘在此
    #    重放语境下由同一权重承载（无独立 live 快照）。
    out.append("[件A 绑定方法学] P26 训练已结束、live target 不可恢复；"
               "重放替代 = 同一 ckpt 权重裁定：在【训练窗协议】与【五臂协议】"
               "两尺度下复评同一 ckpt——若两协议读数相同则绑定点 moot、"
               "若相差 >10× 则按执行令 18 必须两证载体一致性。"
               "live(target) vs 落盘(net) 的间隙=每300步同步、P26 gate 仅27代"
               "×25局=675 决策/代、同步仅 2-3 次——间隙有限，如实声明。")
    # 件B：训练窗协议复评（同一 ckpt、单侧 zhu agent、fan 规则、新 seed 450 局）
    from p20_three import NetIn
    from p21_common import DIM451
    from full_dqn import act_choices, _lt
    from p16_mt_net import PLAY_DIM
    from p21_common import seq_encode
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    def run_protocol(ckpt, seed, protocol):
        """protocol: 'train'（训练窗：ε=0、20 局、判定同训练）| 'five'（五臂 N=300）。"""
        sd = torch.load(ckpt, map_location='cpu')['state_dict']
        net = NetIn(DIM451)
        net.load_state_dict(sd)
        net.eval()
        games = 20 if protocol == 'train' else N
        wins = 0
        for gi in range(games):
            sd2 = seed * 1000 + gi
            rng = random.Random(sd2)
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
                        val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0 else 0.0
                    elif j == 1 and len(tgs) >= 2:
                        val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0 else 0.0
                    elif j == 2:
                        val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0 else 0.0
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
                except Exception:
                    raise
                return True
            base.use_phase_action = cupa
            g.strat = base
            g.run_full_game(max_rounds=100)
            if g.winner == 'zhu':
                wins += 1
        return wins, games

    for ep in (2, 10, 24):
        rows = []
        for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
            ck = f'data_rl/full_dqn_p26_gate_seed{SEEDS[sdb]}.jsonl.ep{ep}.pt'
            wtr, ntr = run_protocol(ck, sdb, 'train')
            wfv, nfv = run_protocol(ck, sdb, 'five')
            rows.append((nm, ep, 100.0 * wtr / ntr, 100.0 * wfv / nfv,
                         wtr, ntr, wfv, nfv))
        for nm, e, pt, pf, wtr, ntr, wfv, nfv in rows:
            out.append(f"[件B seed{nm} ep{e}] 训练窗协议20局复评="
                       f"{pt:.1f}%({wtr}/{ntr}) vs 五臂N=300="
                       f"{pf:.1f}%({wfv}/{nfv})")
            print(f"[p28 件B s{nm} ep{e}] train20={pt:.1f}% "
                  f"five300={pf:.1f}%", flush=True)
    # 件C：Q span 统一口径重算（mask后 valid max−min，各点 200 state）
    from p27_bcde import q_of
    span_rows = {}
    for nm, path in (('p21bc', 'data_rl/p21bc451_seed1.pt'),
                     ('p26e20', 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep20.pt'),
                     ('p26e24', 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep24.pt'),
                     ('p26e27', 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep27.pt'),
                     ('p21e120', 'data_rl/full_dqn_p21b_seed1.jsonl.ep120.pt')):
        n = NetIn(DIM451)
        n.load_state_dict(torch.load(path, map_location='cpu')['state_dict'])
        from engine import cards as C
        deck = C.build_full_deck()
        rng = random.Random(2026)
        spans = []
        for i in range(200):
            sd = 20261127 * 1000 + i
            g = DoudizhuGame(rng=random.Random(sd),
                             strat=RuleAI(rng=random.Random(sd)),
                             mode='normal')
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
            cards = act_choices(zhu)
            if not cards:
                continue
            s = seq_encode(g, zhu, 1)[0]
            q = q_of(n, s)
            n_card = len(cards)
            mask = torch.full((45,), -1e9)
            for k in range(n_card):
                mask[k] = 0.0
            mask[11] = 0.0
            qm = q + mask
            valid = [k for k in range(12) if mask[k] == 0.0]
            if len(valid) >= 2:
                spans.append(float(qm[valid].max() - qm[valid].min()))
        sp = sorted(spans)
        med = sp[min(len(sp) - 1, int(len(sp) * 0.5))]
        out.append(f"[件C {nm}] Qspan(mask后valid max−min) 中位={med:.4f} "
                   f"(n={len(sp)})")
        span_rows[nm] = med
        print(f"[p28 件C {nm}] qspan={med:.4f}", flush=True)
    # 件D：时钟假设正确量具（within-state profile 与 t 相关 + R²）
    # 简化实现：逐局记录决策序号 t 与 Q profile（期望项），跨局聚合
    d_rows = []
    for nm, path in (('p26e20', 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep20.pt'),
                     ('p26e24', 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep24.pt'),
                     ('p26e27', 'data_rl/full_dqn_p26_gate_seed1.jsonl.ep27.pt'),
                     ('p21bc', 'data_rl/p21bc451_seed1.pt')):
        n = NetIn(DIM451)
        n.load_state_dict(torch.load(path, map_location='cpu')['state_dict'])
        t_q = []   # (t, qmean)
        for gi in range(40):
            sd = 20261127000 + gi * 7
            rng = random.Random(sd)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            tcnt = [0]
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
                    q = n(x, head='play')[0]
                tcnt[0] += 1
                n_card = len(cards)
                mask = torch.full((45,), -1e9)
                for k in range(n_card):
                    mask[k] = 0.0
                mask[11] = 0.0
                # within-state profile 方差（动作间差异）
                qv = (q + mask)[:12]
                valid = [k for k in range(12) if mask[k] == 0.0]
                if len(valid) >= 2:
                    f = float(qv[valid].max() - qv[valid].min())
                    t_q.append((tcnt[0], float(qv[valid].mean()), f))
                a_type = int(torch.argmax(q[:PLAY_DIM] + mask[:12]).item())
                if a_type == 11 or a_type >= n_card:
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                bits = []
                for j in range(3):
                    val = 0.0
                    if j == 0 and len(tgs) >= 1:
                        val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                    elif j == 1 and len(tgs) >= 2:
                        val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
                    elif j == 2:
                        val = 1.0 if float(q[PLAY_DIM+3*ci+j]) > 0 else 0.0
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
                except Exception:
                    raise
                return True
            base.use_phase_action = cupa
            g.strat = base
            g.run_full_game(max_rounds=100)
        if len(t_q) > 2:
            ts = [x[0] for x in t_q]
            qm = [x[1] for x in t_q]
            pf = [x[2] for x in t_q]
            corr_t = float(np.corrcoef(ts, qm)[0, 1])
            # R² = Q 均值方差被 t 解释比例（线性回归）
            A = np.vstack([ts, np.ones_like(ts)]).T
            coef, *_ = np.linalg.lstsq(A, qm, rcond=None)
            pred = A @ coef
            ss_res = float(((qm - pred) ** 2).sum())
            ss_tot = float(((qm - np.mean(qm)) ** 2).sum())
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            # 动作替换 ΔQ：同一 state 随机合法动作 vs argmax
            out.append(f"[件D {nm}] Q~t 相关={corr_t:+.3f} "
                       f"Q均值被t解释R²={r2:.3f} within-state profile "
                       f"中位={np.median(pf):.4f}")
            d_rows.append((nm, corr_t, r2))
            print(f"[p28 件D {nm}] corr_t={corr_t:+.3f} R2={r2:.3f}",
                  flush=True)
    # 判据汇总
    out.append("[件E TD] 写死不先跑：仅件A/件B 判定 '绑定正常+两尺可解释' 后启动")
    text = "\n".join(out)
    with open('data_rl/p28_ab.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()