# -*- coding: utf-8 -*-
"""M1 主线接口筛选第一步：触发频率 + 规则行为分布（零训练）。

对 7 个决策接口（save/wuxie/card_from/one_of/effect_option/steal/use_phase扩展）
跑 N 局规则 AI 自对弈，统计每次界面触发：
  - 触发频率（次/局）—— 低频接口直接排除（M1a-1 save+wuxie 教训：几十条样本白做）
  - 该接口在处规则 AI 的选择分布（熵/常数判定：选择是否可分辨）
输出排序表，供「频率 × 信号强度」筛选前 1-2 个接口。

用法: python src/train/diag_interface_freq.py --games 100
"""
import argparse, math, os, random, sys
import torch
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, DQNAgent, IdentityStrat, ReplayBuffer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    tok = Tokenizer(vocab)
    dev = 'cpu'
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    qnet.load_state_dict(torch.load(os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'),
                                    map_location='cpu'), strict=False)
    qnet.eval()

    # 包裹规则 AI 全部决策接口计数（只读，不改行为）
    counters = {}
    def wrap(name, fn):
        def w(*a, **k):
            counters.setdefault(name, Counter())
            # 选择结果摘要（判定可分辨性）
            try:
                r = fn(*a, **k)
            except Exception:
                r = None
            if isinstance(r, bool):
                counters[name][str(r)] += 1
            elif r is None:
                counters[name]['<None>'] += 1
            elif hasattr(r, 'name'):
                counters[name]['card:' + r.name] += 1
            elif isinstance(r, (list, tuple)):
                if len(r) == 0:
                    counters[name]['<empty>'] += 1
                else:
                    counters[name]['list:' + ','.join(
                        getattr(x, 'name', str(x)) for x in r[:3])] += 1
            else:
                counters[name]['val:' + str(r)] += 1
            return r
        return w

    n_games = 0
    for gi in range(args.games):
        rng = random.Random(3000 + gi)
        base = RuleAI(rng=rng)
        # wrap 7 接口 + 保留 use_phase（v6 已有，另算）
        base.save = wrap('save', base.save)
        base.wuxie = wrap('wuxie', base.wuxie)
        base.choose_card_from = wrap('card_from', base.choose_card_from)
        base.choose_one_of = wrap('one_of', base.choose_one_of)
        base.choose_effect_option = wrap('effect_option', base.choose_effect_option)
        base.choose_steal_targets = wrap('steal', base.choose_steal_targets)
        base.use_phase_action = wrap('use_phase', base.use_phase_action)
        base.respond = wrap('respond', base.respond)
        base.choose_discard = wrap('discard', base.choose_discard)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        n_games += 1
        if n_games >= args.games:
            break

    print(f"===== 接口触发频率筛选（{n_games} 局规则 AI 自对弈）=====")
    rows = []
    for name, cnt in counters.items():
        n = sum(cnt.values())
        per_game = n / max(1, n_games)
        # 熵（nat）：分布可分辨性；0 = 常数选择，ln(k) = 均匀 k 类
        tot = sum(cnt.values())
        ent = -sum((v / tot) * math.log(v / tot) for v in cnt.values() if v > 0)
        rows.append((name, per_game, ent, n, len(cnt)))
    rows.sort(key=lambda r: (-r[1], -r[2]))
    print(f"{'接口':<16}{'次/局':>8}{'熵(nat)':>10}{'总触发':>8}{'类别':>6}  判定")
    for name, per, ent, ntot, ncls in rows:
        # 判定：频率 × 可分辨性（熵>0.5 且 次/局>=1 才候选）
        judge = ('候选' if per >= 1.0 and ent > 0.5 else
                 '常数/低频' if ent <= 0.1 or per < 0.3 else '观察')
        print(f"{name:<16}{per:>7.2f}{ent:>10.3f}{ntot:>8}{ncls:>6}  {judge}")
    print("\n[对照] respond/discard 为 M1a/M1b 已测接口（respond 常数 91.8%、discard 整局 14.3pt）")


if __name__ == '__main__':
    main()
