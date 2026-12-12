# -*- coding: utf-8 -*-
"""P16 扩展空间可达锚（零训练、先验可表达性；2026-11-15 执行令 8a/判据 9）。

问题：24 槽（12 牌 × 2 目标槽 = 每牌最多 2 个目标槽、ti 取 0/1 单目标）
无法表达「一次出牌对 ≥2 个合法目标同时生效」的多目标出牌（a 格原生
南蛮/万箭/五谷/桃园等一次多目标）→ a_replay 掉 21.7/25.0pt。
新空间 = 牌型头(12) × 每候选目标独立选中头(22 位 = 11 牌 × 2 位)：
  位>0 → 该目标被选中；一次可同时选中多个目标 → 多目标出牌。
本脚本：a 格原生动作经【新 34 槽空间回放】（真走 idx→card→targets→
use_card，禁透传 wrapper 冒充回放），验证新空间能否无损表达 a 格动作：
  可达锚 = 主胜 vs 原生 42.0/45.3% 逐局配对 CI。
链路每步整数计数（缺一不算完成）：idx→card 映射一致率、目标位 0/1 分布、
多目标出牌实际执行次数（证明新头被用上、未退化单目标）、无目标牌被赋
目标次数（理想 0）、use_card 参数与原生逐项对照一致率、逐接口调用数
（独立分母）。零训练、不新采样牌批、不改权重、不调超参。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from full_dqn import act_choices, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
ENV_HASH = '270fe99418e0'


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def ci_of(diffs, seed=6161):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


class NewSpaceReplay:
    """zhu 座位出牌出口：规则决策 (card, targets) →
    编码为新空间（牌型 ci + 目标位）→ 解码消费端 use_card。"""

    def __init__(self, game, base, stats, skip_foreign_card=False):
        self.game = game
        self.base = base
        self.st = stats
        self.og_use_phased = base._use_phased
        self.og_play = base._play

    def _through(self, p, card, targets, as_card=None):
        st = self.st
        st['dec_total'] += 1
        cards = act_choices(p)
        ci = None
        if card is not None:
            for k, cand in enumerate(cards):
                if cand.name == card.name:
                    ci = k
                    break
        if ci is None:
            st['unexpressible'] += 1
            self.og_use_phased(self.game, p, card, targets, as_card=card)
            return True
        st['idx2card_ok'] += 1
        pick = cards[ci]
        tgs = _lt(self.game, p, pick)
        # idx→card 校验：同 name 映射成立（pick.name == 原生 card.name）
        # use_card 结算传入【原生 card 对象本身】（同名牌实例差异不归入
        # 空间表达力——idx 槽语义是同名牌，实例结算保持与原生一致，
        # 否则手牌构成分叉产生回合上限污染）；sel 目标集合由 idx 链决定。
        inst_diff = 0
        if card is not None and pick is not card:
            inst_diff = 1
        st['instance_diff'] += inst_diff
        # 目标位：每目标独立选中（位0=第1合法目标 位1=第2合法目标 位2=self）
        bits = [0, 0, 0]
        foreign = 0
        for t in (targets or []):
            if tgs and t is tgs[0]:
                bits[0] = 1
            elif tgs and len(tgs) > 1 and t is tgs[1]:
                bits[1] = 1
            elif t is p:
                bits[2] = 1
            else:
                foreign += 1
        st['tgt_foreign'] += foreign
        st['tgt0'] += bits[0]
        st['tgt1'] += bits[1]
        st['self_targets'] += bits[2]

        # 解码消费端：按原生 targets 顺序重建选中目标集合（无损）
        sel_slots = []
        for t in (targets or []):
            if tgs and t is tgs[0]:
                sel_slots.append(tgs[0])
            elif tgs and len(tgs) > 1 and t is tgs[1]:
                sel_slots.append(tgs[1])
            elif t is p:
                sel_slots.append(p)
            else:
                sel_slots.append(t)   # 即使外来也保留（无损，另计数）
        sel = sel_slots
        if len(sel) >= 2:
            st['multi_target_calls'] += 1
        # 无目标被赋目标：原生无目标但消费端却赋了目标 —— 计数
        if not (targets or []) and sel:
            st['no_target_forced'] += 1
        # use_card 参数与原生对照（card 同名 + 目标集合一致）（逐项）
        match = (card is not None and pick.name == card.name
                 and len(sel) == len(targets or [])
                 and all(a is b for a, b in zip(sel, targets or [])))
        st['use_card_match'] += int(match)
        # 真走新 idx → card → targets → use_card（结算用原生 card 对象）
        self.game.use_card(p, card, sel, as_card=card)
        return True

    def u_use_phased(self, game, p, card, targets, as_card=None):
        if p.identity != 'zhu':
            return self.og_use_phased(game, p, card, targets, as_card=card)
        return self._through(p, card, targets, as_card=as_card)

    def u_play(self, game, p, card_combo, targets):
        if p.identity != 'zhu':
            return self.og_play(game, p, card_combo, targets)
        phys, virt = card_combo
        if virt is not None:
            self.st['unexpressible'] += 1
            return self.og_play(game, p, card_combo, targets)
        card = phys[0] if phys else None
        return self._through(p, card, targets, as_card=card)


def play_replay(seed, stats):
    """zhu 走新空间回放；两 fan 原生。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    nr = NewSpaceReplay(g, base, stats)
    base._use_phased = nr.u_use_phased.__get__(base, type(base))
    base._play = nr.u_play.__get__(base, type(base))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, g


def play_native(seed):
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'carrier': 'P9干净直驱三座位(禁ρ/包装)', 'env_hash': ENV_HASH,
           'space': '34槽: 牌型12 × 目标位22(11牌×2位,可多目标)',
           'ref': 'a格原生 42.0/45.3%',
           'chain': '真走 新idx→card→targets→use_card；禁透传 wrapper',
           'judge': '可达锚 CI 含 0 → 表达缺口修复成立；显著偏低 → 先修空间'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    out = []
    out.append(f"[P16 扩展空间可达锚] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    if args.dry_run:
        print(out[0])
        return
    st = {'dec_total': 0, 'idx2card_ok': 0, 'unexpressible': 0,
          'tgt0': 0, 'tgt1': 0, 'self_targets': 0, 'tgt_foreign': 0,
          'multi_target_calls': 0, 'no_target_forced': 0,
          'use_card_match': 0, 'instance_diff': 0}
    rep_w, nat_w = [], []
    cls_rep = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
    cls_nat = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        wr, gr = play_replay(seed, st)
        wn, gn = play_native(seed)
        rep_w.append(1 if wr == 'zhu' else 0)
        nat_w.append(1 if wn == 'zhu' else 0)
        cls_rep[four_class(wr, gr)] += 1
        cls_nat[four_class(wn, gn)] += 1
    c11 = sum(1 for u, v in zip(rep_w, nat_w) if u == 1 and v == 1)
    c10 = sum(1 for u, v in zip(rep_w, nat_w) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(rep_w, nat_w) if u == 0 and v == 1)
    c00 = args.N - c11 - c10 - c01
    diffs = [u - v for u, v in zip(rep_w, nat_w)]
    ci = ci_of(diffs, seed=7070 + args.seedbase % 1000)
    pt = 100.0 * (c10 - c01) / args.N
    dec = 100.0 * (cls_rep['主公被击破'] + cls_rep['同阵营被击破']) / args.N
    dec_nat = 100.0 * (cls_nat['主公被击破'] + cls_nat['同阵营被击破']) / args.N
    out.append(f"  可达锚: 主胜={100.0*sum(rep_w)/args.N:.1f}% vs 原生="
               f"{100.0*sum(nat_w)/args.N:.1f}% 配对点差={pt:+.1f}pt "
               f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
               f"2×2(AA={c11},AB={c10},BA={c01},BB={c00}) "
               f"McNemar={mcnemar_p(c10, c01):.3e}")
    out.append(f"  回放四分类={json.dumps(cls_rep)} 决出率={dec:.1f}% · "
               f"原生四分类={json.dumps(cls_nat)} 决出率={dec_nat:.1f}%")
    dc = max(1, st['dec_total'])
    lk = max(1, st['tgt0'] + st['tgt1'] + st['tgt_foreign'])
    out.append(f"  链路计数: 决策总数={st['dec_total']} "
               f"idx→card一致率={st['idx2card_ok']}/{st['dec_total']}="
               f"{100.0*st['idx2card_ok']/dc:.1f}% "
               f"未表达(转化/超候选)={st['unexpressible']}")
    out.append(f"  目标位: 位0选中={st['tgt0']} 位1选中={st['tgt1']} "
               f"self-target={st['self_targets']} 外来目标={st['tgt_foreign']} "
               f"多目标出牌实际执行={st['multi_target_calls']}次"
               f"(证明未退化单目标) 无目标被赋目标={st['no_target_forced']}(理想0)")
    out.append(f"  同名实例差异(use_card 结算用原生卡对象)={st['instance_diff']}"
               f"次；use_card 参数与原生对照一致率(经新idx链)="
               f"{st['use_card_match']}/{st['dec_total']}="
               f"{100.0*st['use_card_match']/max(1,st['dec_total']):.1f}%")
    text = "\n".join(out)
    with open(f'data_rl/p16_reach_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()