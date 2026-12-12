# -*- coding: utf-8 -*-
"""M3 诊断 A+B 联合测量（2026-11-10 用户：区分 a/b/c 三解释，1 小时内）。

诊断 A（分 a/b）：在 card_from 异牌候选上测选择质量——
  模型(frozen35000) Q 选择 vs init 选择一致率、vs 最优 rollout 选择一致率
诊断 B（分 b/c）：同一局面强制替换决策为每个候选 rollout，测该决策点杠杆上界
  （最优候选 vs 最差候选的整局胜负差，能造成多少胜负变化）

判据：
  A：frozen 显著优于 init（与最优一致率更高）→ 解释 b（学到了但杠杆小）
     A 与 init 无可测差别 → a/c
  B：杠杆上界 ≤1.2pt → 主尺是设计天花板，「未转化胜负」不能当训练失败证据
    B 远大于 1.2pt → 策略没吃到可用杠杆，a/c 成立
"""
import argparse, copy, os, random, sys, statistics, time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=40)     # 决策点样本数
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

    # 采样 card_from 决策点：跑规则局，在地主 choose_card_from 时采集
    samples = []   # (g0 深拷贝局面, picker局部, cards)
    for gi in range(args.samples * 6):
        if len(samples) >= args.samples:
            break
        rng = random.Random(91000 + gi)
        b0 = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=b0, mode='normal')
        g.recorder = None
        collected = []
        og_cf = b0.choose_card_from

        def coll(game, t, picker, area='hejsx', prompt='', force=False):
            cards = t.getPosCards(area)
            if picker.identity == 'zhu' and len(cards) >= 2 and len(collected) < args.samples:
                collected.append((copy.deepcopy(game), picker, list(cards)))
            return og_cf(game, t, picker, area, prompt, force)

        b0.choose_card_from = coll
        g.strat = b0
        try:
            g.run_full_game(max_rounds=80)
        except Exception:
            pass
        # 每局最多取 1 个样本（第一个决策点），防收集过多
        if collected:
            samples.append(collected[0])

    print(f"card_from 决策点样本: {len(samples)}")
    if not samples:
        print("无样本（择牌决策点触发率低）——需扩展采集局数或接受低样本")
        return

    # 对每个样本：模型选择 vs 强制候选 rollout
    f_wins = []     # frozen 选择候选的整局结果
    best_by_rollout = []
    n_conf_f, n_conf_i = 0, 0     # 与最优一致数
    n_total = 0
    lever_spreads = []            # 每点杠杆上界（最优-最差胜负差）
    f_matches = 0                 # frozen 选择=最优 rollout
    i_matches = 0
    for si, (g_snap, picker, cards) in enumerate(samples[:args.samples]):
        # 模型 Q 选择（frozen vs init）—— 用当前局面编码
        rec = _snapshot(g_snap, picker)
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
        f_choice = int(qf_v.argmax().item())
        i_choice = int(qi_v.argmax().item())
        # 每个候选 rollout（强制选该候选后继续整局）
        out_wins = []
        for cj in range(nc):
            g2 = copy.deepcopy(g_snap)
            # 强制 choose_card_from 返回第 cj 张
            forced = cards[cj]
            class FStrat:
                def __init__(self, bb, fc):
                    self.bb = bb
                    self.fc = fc
                def __getattr__(self, name):
                    return getattr(self.bb, name)
                def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                    if picker.identity == 'zhu' and area == 'hejsx':
                        return self.fc
                    return self.bb.choose_card_from(game, t, picker, area, prompt, force)
            g2.strat = FStrat(g2.strat if hasattr(g2, 'strat') and g2.strat is not None else RuleAI(rng=random.Random(7)), forced)
            g2.recorder = None
            try:
                g2.phaseLoop(start=g2.zhu, max_rounds=40)
                out_wins.append(1 if g2.winner == 'zhu' else 0)
            except Exception:
                out_wins.append(0)
        if not out_wins:
            continue
        best_c = out_wins.index(max(out_wins))
        lever = (max(out_wins) - min(out_wins))
        lever_spreads.append(lever)
        n_total += 1
        f_matches += int(f_choice == best_c)
        i_matches += int(i_choice == best_c)
        # 一致率（frozen 与 init 选择相同的比例 → 是否学到不同）
        n_conf_f += int(f_choice == best_c)
        n_conf_i += int(i_choice == best_c)

    n = n_total
    print("===== 诊断 A：选择质量 =====")
    print(f"样本 {n} | frozen 与最优rollout一致率 {100*f_matches/max(1,n):.0f}% "
          f"({f_matches}/{n}) | init 与最优一致率 {100*i_matches/max(1,n):.0f}% ({i_matches}/{n})")
    diff = f_matches - i_matches
    verdict_a = ('frozen-better-than-init (b)' if diff > max(2, n // 20)
                 else ('no-diff (a/c)' if abs(diff) <= max(2, n // 20) else 'frozen-worse-than-init'))
    print("verdict A: " + verdict_a)
    print("===== 诊断 B：决策点杠杆上界 =====")
    if lever_spreads:
        med = statistics.median(lever_spreads)
        print(f"杠杆上界 med {med*100:.0f}pt mean {statistics.mean(lever_spreads)*100:.0f}pt")
        if med * 100 <= 1.2:
            print("verdict B: 杠杆上界 ≤1.2pt → 主尺是设计天花板，未转化胜负≠训练失败 (b)")
        else:
            print(f"verdict B: 杠杆上界 {med*100:.0f}pt >> 1.2pt → 策略没吃到可用杠杆 (a/c)")
    print("注：每决策点候选数 2-6 张（顺手/过河/反馈切牌）；rollout 最深 40 回合")


if __name__ == '__main__':
    main()