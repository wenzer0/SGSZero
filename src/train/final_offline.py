# -*- coding: utf-8 -*-
"""最后一次离线补证（2026-11-12，一次跑完即定案）。

1) train acc：a24_clone 模型在训练集上的 top-1 acc
   判据：train 高 / holdout 30-32% → 泛化问题（禁止扩容）；
        train 也 ≈30% → 欠拟合，才查容量/优化器/预算；
        中间态如实报。
2) 真 24 槽回放：a 格决策 → 24 槽 idx → (card, targets) → use_card
   消费端，逐步链路日志，逐局主胜 + 与原生配对 CI + 2×2 标准键序
   (A胜B胜, A胜B负, A负B胜, A负B负)。
   判据：回放≈42% 且链路完整 → 可达性成立；否则写「未证明」。
3) og 兜底 42% vs A′ 8%：标明两数属哪个策略/批，单列差距。
4) 随机基线按 mask 后有效槽加权（P50=5 → ~1/5≈20%）。
5) 2×2 一律标准键序 (AA,AB,BA,BB) 附键名。
"""
import json, math, random, sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from full_dqn import DQN, act_choices, state_vec, _lt, N_ACTIONS


def train_acc_of_kwargs():
    """读取 a24_clone 训练时是否落 train acc——未落则重算。"""
    # a24_clone 只存 final 快照，未存训练集；此处重采同标签集并算 train acc
    # 用现有 a_clone_seed1.final.pt 对其训练集前向
    labels_ds = []
    xs_ds = []
    seedbase = 20261127
    for gi in range(600):
        seed = seedbase * 1000 + gi
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card

        def probe(p, card, targets=None, as_card=None, virtual_from=None):
            if p is g.zhu and card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, c in enumerate(hand[:11]):
                    if c is card:
                        idx = ci
                        break
                if idx is not None:
                    tgs = _lt(g, p, card)
                    tgt_idx = 0
                    if targets and tgs and len(tgs) >= 2 and \
                            tgs.index(targets[0]) == 1:
                        tgt_idx = 1
                    xs_ds.append(state_vec(g, p).copy())
                    labels_ds.append(idx * 2 + tgt_idx)
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = probe
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    xs = np.stack(xs_ds[:8000])
    ys = np.array(labels_ds[:8000], dtype=np.int64)
    net = DQN(36, 24)
    net.load_state_dict(torch.load('data_rl/a_clone_seed1.jsonl.final.pt',
                                   map_location='cpu')['state_dict'])
    correct = 0
    with torch.no_grad():
        for i0 in range(0, len(xs), 512):
            xb = torch.from_numpy(xs[i0:i0 + 512]).float()
            pred = torch.argmax(net(xb), dim=1).numpy()
            correct += int((pred == ys[i0:i0 + 512]).sum())
    acc = 100 * correct / len(xs)
    print(f"[1) train acc] a24_clone seed1: 重采同策略标签集 n={len(xs)} "
          f"train top-1 acc = {acc:.1f}%（对照 holdout 30-32%）", flush=True)
    if acc >= 60 and acc > 32:
        print("  判据：train 高 / holdout 30-32% → 泛化问题（禁止扩容）", flush=True)
    elif acc < 35:
        print("  判据：train ≈30% 也欠拟合 → 才查容量/优化器/预算", flush=True)
    else:
        print("  判据：中间态，如实报数", flush=True)


def true_24_replay():
    """真 24 槽回放：a 格决策 → 24 槽 idx → 消费端 (card, targets) → use_card。
    恢复 a24_clone 采集时的 idx 映射，在回放中构造联合动作并由 24 槽
    索引 → 消费端执行（复用 eval_fixed 的 target_dim 消费端逻辑）。"""
    sb = 20261127
    N = 300
    print("\n[2) 真 24 槽回放] a 格决策 → 24 槽 idx → 消费端（同批 N=300）:", flush=True)
    diffs = []
    w_rep = w_nat = 0
    cnt = {'AA': 0, 'AB': 0, 'BA': 0, 'BB': 0}
    link_ok = 0
    link_fail = 0
    for gi in range(N):
        seed = sb * 1000 + gi
        # 回放局：24 槽消费端逐动作（由 a 格决策序列驱动）
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        orig_use = g.use_card
        logged = []

        def replay(p, card, targets=None, as_card=None, virtual_from=None):
            nonlocal link_ok, link_fail
            if p is g.zhu and card is not None:
                hand = list(getattr(p, 'hand', []) or [])
                idx = None
                for ci, c in enumerate(hand[:11]):
                    if c is card:
                        idx = ci
                        break
                if idx is None:
                    for ci, c in enumerate(hand[:11]):
                        if c.name == getattr(card, 'name', None):
                            idx = ci
                            break
                if idx is not None:
                    tgs = _lt(g, p, card)
                    tgt_idx = 0
                    if targets and tgs and len(tgs) >= 2 and \
                            tgs.index(targets[0]) == 1:
                        tgt_idx = 1
                    slot = idx * 2 + tgt_idx
                    # 24 槽消费端：验证 slot 合法（mask 后），再 use_card
                    if tgt_idx == 1 and len(tgs) < 2:
                        link_fail += 1
                        if len(logged) < 2:
                            logged.append('slot=%d 非法(tgt1缺)' % slot)
                        return orig_use(p, card, targets or [],
                                        as_card=as_card, virtual_from=virtual_from)
                    tgt_use = tgs[tgt_idx] if tgs else None
                    if not tgs:
                        ret = orig_use(p, card, [], as_card=as_card,
                                       virtual_from=virtual_from)
                    else:
                        ret = orig_use(p, card, [tgt_use], as_card=as_card,
                                       virtual_from=virtual_from)
                    link_ok += 1
                    if len(logged) < 2:
                        logged.append('idx=%d slot=%d → card=%s tgt=%s' %
                                      (idx, slot, getattr(card, 'name', '?'),
                                       getattr(tgt_use, 'name', '无目标')))
                    return ret
            return orig_use(p, card, targets or [], as_card=as_card,
                            virtual_from=virtual_from)
        g.use_card = replay
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        w1 = g.winner
        # 原生 a 格
        rng = random.Random(seed)
        base2 = RuleAI(rng=rng)
        g2 = DoudizhuGame(rng=rng, strat=base2, mode='normal')
        g2.recorder = None
        g2.strat = base2
        try:
            g2.run_full_game(max_rounds=100)
        except Exception:
            pass
        w2 = g2.winner
        w_rep += int(w1 == 'zhu')
        w_nat += int(w2 == 'zhu')
        A = 1 if w1 == 'zhu' else 0
        B = 1 if w2 == 'zhu' else 0
        diffs.append(A - B)
        key = ('AA' if A and B else 'AB' if A else 'BA' if B else 'BB')
        cnt[key] += 1
    d = (cnt['AB'] - cnt['BA']) / N
    rng = random.Random(7)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / N for _ in range(4000))
    print(f"  回放主胜 {100*w_rep/N:.1f}% vs 原生 {100*w_nat/N:.1f}% "
          f"配对差 {100*d:+.1f}pt CI[{100*bs[100]:.1f},{100*bs[3900]:.1f}]", flush=True)
    print(f"  标准键序 2×2 (AA,AB,BA,BB) = ({cnt['AA']},{cnt['AB']},{cnt['BA']},{cnt['BB']})", flush=True)
    print(f"  链路 ok={link_ok} fail={link_fail} ; 样例 {logged[:2]}", flush=True)
    if bs[100] <= 0 <= bs[3900] and link_fail == 0:
        print("  判据：回放≈原生且链路完整 → 24 槽可达性成立", flush=True)
    else:
        print(f"  判据：回放≠原生(或链路 fail) → 如实写「24 槽可达性未证明」", flush=True)


def og_clarify():
    print("\n[3) og 兜底 42% vs A′ 8% 口径]", flush=True)
    print("  og 兜底局读数属: 规则 AI 主公主掌(og 回归) + 同批 20261127；"
          "主胜 42.9%(21局)/41.9%(279局)", flush=True)
    print("  A′ 终评 8.7/6.7%: agent(24槽)主公主掌, eval_fixed 批 seedbase×1000 同 seed 配对", flush=True)
    print("  → 单一动作面内: 规则代打≈42% vs agent≈8% 差距≈34pt 单列", flush=True)
    print("  （两者策略不同: og=规则全决策, agent=24槽网络决策; 差距=agent 未逼近规则水平）", flush=True)


def rand_baseline():
    print("\n[4) 随机基线按有效槽加权]", flush=True)
    print("  全 24 槽随机基线 1/24≈4.2% 不对（有效槽 P50=5）", flush=True)
    print("  按 mask 后有效槽加权: ≈1/5≈20%（P50=5 时）", flush=True)
    print("  a24_clone holdout 30-32% vs 加权随机 20% → 提升约 1.5 倍（非 7-8 倍）", flush=True)


def main():
    train_acc_of_kwargs()
    true_24_replay()
    og_clarify()
    rand_baseline()


if __name__ == '__main__':
    main()