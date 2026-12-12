# -*- coding: utf-8 -*-
"""M1 筛选第 1 步（零成本）：7 接口「老师选择恒定率 + 地主侧有效点/局」。

协议（2026-11-07 补）：任何翻转/替代对照之前，必须先报老师在该点选择恒定率；
恒定率 ≈100% 时该对照不提供决策质量信息（B1=B2 教训）。

每个接口统计（300 局规则 AI 自对弈）：
  - 有效点/局（全场 + 地主侧分开）
  - 有效点上老师返回值分布：
      bool 接口 → 恒定率 = 众数占比（True/False 各占几成）
      多候选接口 → 唯一类别数 + top1 类别占比（类别=返回值摘要）
  - 结论标注：常数函数 / 近似确定性 / 状态相关

用法: python src/train/diag_interface_sameness.py --games 300
"""
import argparse, math, os, random, sys
from collections import Counter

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

    # keys: 接口 -> { 'eff': n, 'zhu_eff': n, 'by': Counter(摘要), 'zhu_by': Counter(摘要) }
    S = {}

    def sk(name):
        if name not in S:
            S[name] = {'eff': 0, 'zhu_eff': 0, 'by': Counter(), 'zhu_by': Counter()}
        return S[name]

    def note_eff(name, p, r):
        d = sk(name)
        d['eff'] += 1
        if getattr(p, 'identity', None) == 'zhu':
            d['zhu_eff'] += 1
        summ = summarize(r)
        d['by'][summ] += 1
        if getattr(p, 'identity', None) == 'zhu':
            d['zhu_by'][summ] += 1

    def summarize(r):
        if isinstance(r, bool):
            return 'T' if r else 'F'
        if r is None:
            return '<N>'
        if hasattr(r, 'name'):
            return 'card:' + r.name
        if isinstance(r, (list, tuple)):
            if not r:
                return '<[] >'
            return 'list:' + ','.join(getattr(x, 'name', str(x)) for x in r[:3])
        return 'val:' + str(r)

    def wrap(name, fn, eff_fn):
        def w(*a, **k):
            try:
                eff = eff_fn(*a, **k)
            except Exception:
                eff = False
            r = fn(*a, **k)
            if eff:
                p = a[1] if name in ('save', 'wuxie', 'one_of', 'effect_option', 'steal') else None
                # save(savior) wuxie(p) card_from(t) one_of(p) effect_option(p) steal(p)
                if name == 'card_from':
                    p = a[2]
                note_eff(name, p, r)
            return r
        return w

    n_games = 0
    for gi in range(args.games):
        rng = random.Random(4000 + gi)
        base = RuleAI(rng=rng)
        # save 有效点 = 规则存在真实二选（友方+有桃/可急救 或 友方濒死可动用资源）。
        # 规则分支：非友方恒不救；友方有桃/急救恒救 → 常数函数。
        from engine.attitude import is_friend as _if
        base.save = wrap('save', base.save,
            lambda game, savior, dying: (
                _if(game, savior, dying)
                and (any(c.name == 'tao' for c in savior.hand)
                     or ('jijiu' in savior.skills and game.current is not savior
                         and any(c.color == 'red' for c in savior.hand)))))
        base.wuxie = wrap('wuxie', base.wuxie,
            lambda game, p, ev: ev.get('card') is not None
            and (ev.get('card').name in ('nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
                                         'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
                                         'binglinchengxia', 'lebu'))
            and not (ev.get('player') and ev['player'].identity == p.identity)
            and any(t is p or (t and t.identity == p.identity) for t in (ev.get('targets') or []))
            and any(c.name == 'wuxie' for c in p.hand))
        def _eff_card_from(game, t, picker, *a, **k):
            area = a[0] if a else k.get('area', 'hejsx')
            try:
                return len(t.getPosCards(area)) >= 2
            except Exception:
                return False
        base.choose_card_from = wrap('card_from', base.choose_card_from, _eff_card_from)
        base.choose_one_of = wrap('one_of', base.choose_one_of,
            lambda game, p, cards, *a, **k: cards is not None and len(cards) >= 2)
        base.choose_effect_option = wrap('effect_option', base.choose_effect_option,
            lambda game, p, skill, options: options is not None and len(options) >= 2)
        base.choose_steal_targets = wrap('steal', base.choose_steal_targets,
            lambda game, p, num=2, *a, **k: sum(1 for q in game.alive_players()
                                                if q is not p and q.countCards('h') > 0) >= 2)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        n_games += 1
        if n_games >= args.games:
            break

    print(f"===== 老师选择恒定率 + 地主侧有效点（{n_games} 局规则自对弈）=====")
    order = ('wuxie', 'save', 'card_from', 'one_of', 'effect_option', 'steal')
    for name in order:
        d = S.get(name)
        if not d or d['eff'] == 0:
            print(f"{name:<14} 无有效点")
            continue
        eff_r = d['eff'] / n_games
        zhu_r = d['zhu_eff'] / n_games
        tot = sum(d['by'].values())
        top_k, top_n = d['by'].most_common(1)[0]
        const_rate = 100.0 * top_n / tot
        ncls = len(d['by'])
        # 判定
        if const_rate >= 99.5:
            verdict = '常数函数（无条件固定选择）——对照不提供决策质量信息'
        elif const_rate >= 80:
            verdict = '近似确定性（少数分支）——对照信息有限'
        else:
            verdict = '状态相关选择——值得多臂探针'
        print(f"{name:<14} 有效 {eff_r:.2f}/局 | 地主侧 {zhu_r:.2f}/局 | "
              f"有效点类别 {ncls} | 最频 '{top_k}' {const_rate:.0f}% → {verdict}")
    print("\n[口径] wuxie 600 对实测地主侧翻转 1.26/局（vs 全场 8.09 差 6 倍，勿混用）")


if __name__ == '__main__':
    main()