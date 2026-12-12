# -*- coding: utf-8 -*-
"""M1b R3 四个只读观察项（用户第五节，不改训练逻辑，10 分钟量级）。

固定弃牌状态（规则弃牌分布采集），对指定 ckpt 读 m1a_head 输出，报：
① r_dense 均值/最大值/分布          → 坐实「纯惩罚、上界=复刻规则」
② target 里 rws 与 γV(s') 量级占比    → 终局胜负被挤出 target？
③ 按 V_v6(s') 优/劣势分层看 Jaccard  → BCE 锚与 TD 系统性对抗？
④ 被弃集合（模型 top-num）规则价值总和 → 区分有益/有害偏离（比 Jaccard 更贴代价）

用法: python src/train/diag_obs_m1b.py --ckpt data_rl/sg2_m1b_r3/dqn_ep2000.pt
"""
import argparse, io, os, random, statistics, sys, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--games', type=int, default=60)
    ap.add_argument('--max-states', type=int, default=200)
    ap.add_argument('--ckpt-v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--head-orig', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc, DECISION)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from types import SimpleNamespace

    def val_of(c):
        nm = c.get('name') if isinstance(c, dict) else getattr(c, 'name', None)
        if nm in ('shan', 'tao', 'wuxie'):
            return 3
        if nm in ('sha', 'wuzhong', 'juedou', 'nanman', 'wanjian',
                  'guohe', 'shunshou', 'taoyuan'):
            return 2
        return 1

    tok = Tokenizer(vocab)
    dev = 'cpu'
    q_rl = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location='cpu')
    q_rl.load_state_dict(ck, strict=False)
    q_rl.eval()
    q_v6 = QNet(len(vocab), self_id=vocab['[SELF]'])
    q_v6.load_state_dict(torch.load(args.ckpt_v6, map_location='cpu'), strict=False)
    q_v6.eval()

    # --- 固定状态：规则弃牌 rollout（状态分布 = 规则分布） ---
    states = []   # (t, m, hp24, n_h, num, 排序序价值 list, 规则弃集合价值, 模型弃集合价值)
    for gi in range(args.games):
        rng = random.Random(50000 + gi)
        base = RuleAI(rng=rng)
        agent = DQNAgent(q_rl, tok, vocab, ReplayBuffer(8), dev, tau=0.0, n_step=3)
        agent.opp = base
        agent.m1a_on = False
        agent.m1a_respond_on = False
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        agent.game = g
        g.recorder = None
        orig_cd = base.choose_discard
        def cd(game, p, num, area='h', prompt=''):
            cards = p.getPosCards(area)
            v0 = [val_of(c) for c in cards]
            rec = _snapshot(game, p)
            st = rec['state']
            hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                            str(c.get('suit') or ''),
                                                            str(c.get('name'))))
            e = _enc(rec, tok, vocab, dev)
            if e is not None:
                t, m, hp = e
                hp_abs = hp[0]
                n_h = min(len(hand_sorted), int((hp_abs >= 0).sum()))
                if n_h >= 2:
                    hp24 = torch.full((1, 24), -1, dtype=torch.long)
                    hp24[0, :n_h] = hp_abs[:n_h]
                    vs_ord = [val_of(h) for h in hand_sorted[:n_h]]
                    rule_pick_val = sum(v0[idx] for idx in sorted(
                        range(len(cards)), key=lambda i: v0[i])[:num])
                    states.append((t, m, hp24, n_h, int(num), vs_ord, rule_pick_val))
            return orig_cd(game, p, num, area, prompt)
        base.choose_discard = cd
        g.strat = IdentityStrat(agent, base)
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        if len(states) >= args.max_states:
            break
    random.shuffle(states)
    states = states[:args.max_states]

    # --- 读 RL ckpt 的 m1a 输出 ---
    r_denses, jacs = [], []
    model_vals = []
    v6_vals = []          # 该状态 v6 头的 Q.max()（V(s') 量级代理：冻结、训练中恒定）
    jac_adv, jac_dis = [], []   # 优势/劣势局面分层
    nh_adv, nh_dis = [], []     # 分层候选数（混杂检验）
    for t, m, hp24, n_h, num, vs_ord, rv in states:
        cm = (hp24 >= 0).long()
        dt = torch.tensor([DECISION['discard']])
        with torch.no_grad():
            q = q_rl(t, m, hp24, cm, decision_type=dt)[0][:n_h].tolist()
        pick = sorted(range(n_h), key=lambda i: q[i], reverse=True)[:num]
        rule_pick = sorted(range(n_h), key=lambda i: vs_ord[i])[:num]
        mv = sum(vs_ord[i] for i in pick)          # 模型弃集合价值
        ru = sum(vs_ord[i] for i in rule_pick)     # 规则弃集合价值（理论下界）
        r_denses.append((ru - mv) / 4.0)
        model_vals.append(mv)
        inter = len(set(pick) & set(rule_pick))
        jac = inter / max(1, len(set(pick) | set(rule_pick)))
        jacs.append(jac)
        # v6 头 V(s') 代理：冻结 q_head 的 max（不含 pass 槽；量级近似足够）
        with torch.no_grad():
            vq = q_v6(t, m, hp24)[0][:n_h]
            v6_vals.append(float(vq.max()))
        if vq.max().item() >= 0:
            jac_adv.append(jac)
            nh_adv.append(n_h)
        else:
            jac_dis.append(jac)
            nh_dis.append(n_h)

    n = len(states)
    rd_mean = statistics.mean(r_denses)
    rd_max = max(r_denses)
    mv_mean = statistics.mean(model_vals)
    rv_mean = statistics.mean(s[6] for s in states)
    # ② 量级占比：rws≈r_dense（v6 无下一状态，用 -1~0 的稠密项均值代理），
    #    V_v6 用均值代理。占比只有量级意义。
    v6_mean = statistics.mean(v6_vals)
    rws_mag = abs(rd_mean)
    v6_mag = abs(v6_mean)
    print(f"===== M1b 四个只读观察项（ckpt {os.path.basename(args.ckpt)}，{n} 状态）=====")
    print(f"① r_dense: 均值 {rd_mean:+.3f} | 最大值 {rd_max:+.3f}"
          f" → {'纯惩罚，上界=复刻规则（r_dense=(rule-model)/4 恒≤0）' if rd_max <= 0.001 else '存在正向空间（max>0）'}")
    print(f"② 量级占比: |rws|≈{rws_mag:.3f} vs |V_v6(s')|≈{v6_mag:.3f}"
          f" → {'rws 主导，终局胜负被挤出 target' if rws_mag > v6_mag else 'V next 主导'}")
    # ③ 只报数值+候选均值+按候选数的随机基线参考（不自动下机制结论，预测已撤回）
    cb = 100 * abs(statistics.mean(jac_adv) - statistics.mean(jac_dis))
    print(f"③ 分层 Jaccard: 优势局 {100*statistics.mean(jac_adv):.0f}% (n={len(jac_adv)}, 候选均值 {statistics.mean(nh_adv):.1f})"
          f" | 劣势局 {100*statistics.mean(jac_dis):.0f}% (n={len(jac_dis)}, 候选均值 {statistics.mean(nh_dis):.1f})"
          f" | 差 {cb:.0f}pt")
    def _rand_exp(nh_h):
        # 均匀随机选平均 num(≈1.8) 张 vs 规则集的期望 Jaccard
        num = 1.8
        if nh_h < 1:
            return 0.0
        inter = num * num / nh_h
        union = 2 * num - inter
        return 100 * inter / max(1e-9, union)
    rb_a = statistics.mean(_rand_exp(nh) for nh in nh_adv) if nh_adv else 0
    rb_d = statistics.mean(_rand_exp(nh) for nh in nh_dis) if nh_dis else 0
    print(f"  随机基线参考(按候选数, num≈1.8): 优势 {rb_a:.0f}% | 劣势 {rb_d:.0f}%")
    print(f"④ 被弃集合规则价值: 模型 {mv_mean:.2f} vs 规则 {rv_mean:.2f}"
          f" → {'有益偏离(弃得更便宜，若模型<规则)' if mv_mean < rv_mean - 0.05 else '有害偏离(错弃高价值牌，若模型>规则)'}")
    print(f"  (对照 Jaccard 全 {100*statistics.mean(jacs):.1f}% — 若价值差好但 Jaccard 掉 = 有益偏离)")


if __name__ == '__main__':
    main()
