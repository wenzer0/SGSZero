# -*- coding: utf-8 -*-
"""M1 主线筛选第二步：有效决策点频率（零训练）。

熵与调用频率都不量「不同动作导致不同胜负」：
  熵 = 老师行为多样性（discard 3.96 却十轮阴性 = 反例）
  调用次数 = 含大量空调用（wuxie/save 对每个存活者轮流问，多数没得选）
替代尺子：调用时刻「存在 ≥2 合法候选」的有效决策点次数 / 局。

bool 接口有效判定（状态检查，非返回值）：
  save   : 救人方手牌有桃，或急救技能+回合外+红牌（True/False 都合法）
  wuxie  : 响应方手牌有「无懈可击」（打/不打都合法）
多候选接口：候选列表 len>=2。

用法: python src/train/diag_interface_effective.py --games 300
"""
import argparse, os, random, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=300)
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    import torch

    tok = Tokenizer(vocab)
    dev = 'cpu'
    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    qnet.load_state_dict(torch.load(os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'),
                                    map_location='cpu'), strict=False)
    qnet.eval()

    # 有效决策点计数（调用时刻状态检查）
    stats = {}

    def count_effective(name, ok):
        stats.setdefault(name, [0, 0])   # [有效, 总调用]
        stats[name][1] += 1
        if ok:
            stats[name][0] += 1

    def wrap_eff(name, fn, eff_fn):
        def w(*a, **k):
            try:
                ok = eff_fn(*a, **k)
            except Exception:
                ok = False
            count_effective(name, ok)
            return fn(*a, **k)
        return w

    n_games = 0
    for gi in range(args.games):
        rng = random.Random(4000 + gi)
        base = RuleAI(rng=rng)
        # save: 救人方有桃 或 可急救
        base.save = wrap_eff('save', base.save,
            lambda game, savior, dying: (
                any(c.name == 'tao' for c in savior.hand)
                or ('jijiu' in savior.skills and game.current is not savior
                    and any(c.color == 'red' for c in savior.hand))))
        # wuxie: 响应方有「无懈可击」
        base.wuxie = wrap_eff('wuxie', base.wuxie,
            lambda game, p, ev: ev.get('card') is not None
            and any(c.name == 'wuxie' for c in p.hand))
        # card_from / one_of：显式函数（lambda 位置参数错位会导致判定恒 False）
        def _eff_card_from(game, t, picker, *a, **k):
            area = a[0] if len(a) > 0 else k.get('area', 'hejsx')
            try:
                return len(t.getPosCards(area)) >= 2
            except Exception:
                return False
        def _eff_one_of(game, p, cards, *a, **k):
            return (cards is not None) and len(cards) >= 2
        base.choose_card_from = wrap_eff('card_from', base.choose_card_from, _eff_card_from)
        base.choose_one_of = wrap_eff('one_of', base.choose_one_of, _eff_one_of)
        # effect_option: 选项 >=2
        base.choose_effect_option = wrap_eff('effect_option', base.choose_effect_option,
            lambda game, p, skill, options: options is not None and len(options) >= 2)
        # steal: 可选目标 >=2
        def _eff_steal(game, p, num=2, *a, **k):
            return sum(1 for q in game.alive_players()
                       if q is not p and q.countCards('h') > 0) >= 2
        base.choose_steal_targets = wrap_eff('steal', base.choose_steal_targets, _eff_steal)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        n_games += 1
        if n_games >= args.games:
            break

    print(f"===== 有效决策点频率（{n_games} 局规则自对弈，调用时 ≥2 合法候选）=====")
    print(f"{'接口':<14}{'调用/局':>9}{'有效/局':>9}{'有效占比':>9}{'95% CI(有效/局)':>16}")
    rows = []
    for name in ('save', 'wuxie', 'card_from', 'one_of', 'effect_option', 'steal'):
        eff, tot = stats.get(name, [0, 0])
        rate = eff / max(1, n_games)
        call_r = tot / max(1, n_games)
        share = 100.0 * eff / max(1, tot)
        # 泊松近似：rate ± 1.96*sqrt(rate/n_games)
        import math
        half = 1.96 * math.sqrt(rate / max(1, n_games)) if (rate > 0 and n_games > 0) else 0.0
        rows.append((name, call_r, rate, share, half))
    rows.sort(key=lambda r: -r[2])
    for name, call_r, rate, share, half in rows:
        print(f"{name:<14}{call_r:>8.2f}{rate:>8.2f}{share:>8.0f}%"
              f"[{rate-half:>6.2f},{rate+half:>6.2f}]")
    print("\n[对照] 原始调用频率: wuxie 35.07 / save 5.38 / card_from 3.62 / one_of 2.15 / steal 0.76 / effect_option 0.08")
    print("说明：有效决策点 = 调用时刻存在 ≥2 合法候选（bool 接口:真可打/可救才算）")


if __name__ == '__main__':
    main()
