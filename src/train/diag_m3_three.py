# -*- coding: utf-8 -*-
"""M3 三样补测（2026-11-10 用户 1 小时盒，c 优先判据分支）。

(1) 信号密度普查：接口 x 每局频次 x 异牌可分数 x rollout 分化数 x 有效带标签样本
(2) 诊断 B 重跑：max_rounds 完整局、30+ 点全报、全样本期望杠杆、每候选多次 rollout 给胜率差
(3) 诊断 A 重做：>=60 个 card_from 决策点、配对 McNemar 不一致对数、
    「最优」只在分化点定义（未分化点剔除）、CI 半宽

判据分支（用户）：
  b 排除且密度够 -> 换信号前先扩覆盖
  b 排除但密度<每局1个 -> 不调 reward，改学习目标（高频二元决策的方向）
  b 复活（期望杠杆接近/<=1.2pt）-> 换评估对象/动作级回报，训练算法不动
  走到「需要改学习目标」才回来拍板。
"""
import argparse, copy, os, random, statistics, sys, time, math
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=60)      # 决策点上限（时间盒）
    ap.add_argument('--rollouts', type=int, default=3)     # 每候选 rollout 次数（胜率差）
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--frozen', default=os.path.join(ROOT, 'data_rl', 'm3_run', 'm3_35000.ckpt'))
    ap.add_argument('--init', default=os.path.join(ROOT, 'data_rl', 'm3_run', 'm3_init.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, _snapshot, _enc
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = args.device
    base = torch.load(args.v6, map_location='cpu')

    def build(path):
        q = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        own = q.state_dict()
        for k, v in base.items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
        sd = torch.load(path, map_location='cpu')
        sd = sd.get('model', sd) if isinstance(sd, dict) and 'model' in sd else sd
        for k, v in sd.items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
        q.load_state_dict(own, strict=False)
        q.eval()
        return q

    qf = build(args.frozen)
    qi = build(args.init)

    # ---- 采集 card_from 决策点（完整局，记录局面快照+候选） ----
    samples = []
    total_games = 0
    while len(samples) < args.points and total_games < args.points * 6:
        total_games += 1
        rng = random.Random(92000 + total_games)
        b0 = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=b0, mode='normal')
        g.recorder = None
        collected = []
        og_cf = b0.choose_card_from
        def coll(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(collected) < args.points:
                collected.append((copy.deepcopy(game), list(cards)))
            return og_cf(game, t, picker, area, prompt, force)
        b0.choose_card_from = coll
        g.strat = b0
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        if collected:
            samples.append(collected[0])

    print(f"===== M3 三样补测 =====")
    print(f"采集 {len(samples)} 决策点 / {total_games} 局 → 每局 card_from 决策点 "
          f"{len(samples)/max(1,total_games):.2f}")

    # ---- 每决策点：候选 rollout（完整局，胜率差用多次平均） ----
    results = []   # (n_cand, 分化?, 期望杠杆, out_win_ratios)
    n_diff_total = 0
    for si, (g_snap, cards) in enumerate(samples[:args.points]):
        nc = min(len(cards), 8)
        if nc < 2:
            continue
        win_ratios = []
        for cj in range(nc):
            wins = 0
            for rk in range(args.rollouts):
                g2 = copy.deepcopy(g_snap)
                forced = cards[cj]
                class FStrat:
                    def __init__(self, bb, fc):
                        self.bb = bb
                        self.fc = fc
                    def __getattr__(self, name):
                        return getattr(self.bb, name)
                    def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                        if area == 'hejsx':
                            return self.fc
                        return self.bb.choose_card_from(game, t, picker, area, prompt, force)
                g2.strat = FStrat(g2.strat if hasattr(g2, 'strat') and g2.strat is not None else RuleAI(rng=random.Random(7)), forced)
                g2.recorder = None
                try:
                    g2.phaseLoop(start=g2.zhu, max_rounds=100)  # 完整局
                    wins += (1 if g2.winner == 'zhu' else 0)
                except Exception:
                    pass
            win_ratios.append(wins / args.rollouts)
        lever = max(win_ratios) - min(win_ratios)
        diff_pt = lever * 100
        n_diff = 1 if diff_pt > 0 else 0
        n_diff_total += n_diff
        results.append((nc, n_diff, diff_pt, win_ratios))

    n = len(results)
    exp_lever = statistics.mean(r[2] for r in results)   # 全样本期望杠杆（含未分化）
    med_lever = statistics.median(r[2] for r in results)
    diff_pts = [r[2] for r in results if r[2] > 0]
    print(f"===== (2) 诊断 B 重跑（完整局） =====")
    print(f"决策点 {n} | 分化点 {n_diff_total} ({100*n_diff_total/max(1,n):.0f}%)")
    print(f"全样本期望杠杆 {exp_lever:.1f}pt | 中位 {med_lever:.1f}pt | "
          f"分化点杠杆中位 {(statistics.median(diff_pts) if diff_pts else 0):.1f}pt")
    if exp_lever > 1.2:
        print("verdict B: 全样本期望杠杆 >> 1.2pt -> b 排除（杠杆存在但策略没吃到）")
    else:
        print(f"verdict B: 期望杠杆 {exp_lever:.1f}pt <= 1.2pt -> b 复活（设计天花板）")

    # ---- (3) 诊断 A 重做：配对 McNemar，最优只在分化点定义 ----
    f_correct, i_correct, f_only, i_only, undefined = 0, 0, 0, 0, 0
    for si, (g_snap, cards) in enumerate(samples[:args.points]):
        rec = _snapshot(g_snap, g_snap.zhu)
        e = _enc(rec, tok, vocab, dev)
        if e is None:
            continue
        t, m, hp = e
        hp_abs = hp[0]
        nv = int((hp_abs >= 0).sum())
        nc = min(len(cards), nv)
        if nc < 2:
            continue
        cand_pos = torch.full((1, nc), -1, dtype=torch.long).to(dev)
        for j in range(nc):
            cand_pos[0, j] = int(hp_abs[j].item())
        cmask = torch.ones((1, nc), dtype=torch.long).to(dev)
        with torch.no_grad():
            qf_v = qf(t, m, cand_pos, cmask, decision_type=torch.tensor([5]).to(dev))[0]
            qi_v = qi(t, m, cand_pos, cmask, decision_type=torch.tensor([5]).to(dev))[0]
        f_ch = int(qf_v.argmax().item())
        i_ch = int(qi_v.argmax().item())
        # 该点是否分化（用前面 rollout 结果）
        r = results[si] if si < len(results) else None
        if r is None or r[1] == 0:
            undefined += 1      # 未分化 → 无「最优」标签，剔除
            continue
        best_c = r[3].index(max(r[3]))
        f_correct += int(f_ch == best_c)
        i_correct += int(i_ch == best_c)
        f_only += int(f_ch == best_c and i_ch != best_c)
        i_only += int(i_ch == best_c and f_ch != best_c)
    na = f_correct + i_correct
    print(f"===== (3) 诊断 A 重做（分化点配对） =====")
    print(f"决策点 {n} | 未分化剔除 {undefined} | 分化标签点 {len(results)-undefined}")
    print(f"配对不一致: frozen对/init错 {f_only} | init对/frozen错 {i_only}"
          f"（frozen 对=1 错=0 vs init 对=0 错=1）")
    if f_only + i_only > 0:
        p_f = f_only / max(1, f_only + i_only)
        se = math.sqrt(p_f * (1 - p_f) / max(1, f_only + i_only))
        print(f"McNemar 类: frozen 优占比 {100*p_f:.0f}% | 差 {100*(2*p_f-1):+.0f}pt "
              f"CI半宽 {100*1.96*se:.0f}pt")
    else:
        print("无配对不一致（frozen 与 init 在分化点上选法完全一致）")
    print("注：本样本数受 1 小时盒限制，CI 半宽 <5pt 才严格有效；否则只报方向")

    # ---- (1) 信号密度普查 ----
    print(f"===== (1) 信号密度普查 =====")
    est_per_game = len(samples) / max(1, total_games)
    print(f"card_from 决策点/局: {est_per_game:.2f}")
    print(f"异牌候选>=2 的决策点占比: {100*sum(1 for r in results)/max(1,n):.0f}%")
    print(f"rollout 分化决策点占比: {100*n_diff_total/max(1,n):.0f}%")
    eff_per_game = est_per_game * n_diff_total / max(1, n)
    print(f"有效带标签决策点/局 ≈ {eff_per_game:.2f}"
          f"（分化点 x 频次；每局<1 则换任何 reward 无效）")


if __name__ == '__main__':
    main()