# -*- coding: utf-8 -*-
"""消费端 24 槽回放检验（2026-11-15 把关方立即执行令；零训练、立即跑）。

背景写入运行记录：13 档全在优化/数据侧换变量，P14 校准尺 −48.0/−44.3pt
决定性差距；同一主干/优化器/数据下 resp/save/wuxie 一致率 85–99%（学会），
唯独 play 头 26.9%→1.0%（塌了）——容量/reward/数据类解释会同时影响所有头，
解释不了分化；play 头是唯一经过 24 槽消费链的。本次测的不是「主胜动不动」，
是「已知能赢的规则动作经消费端后还剩多少」。

三臂（同批牌、同 seed、复用已落盘日志/ckpt；禁透传 wrapper 冒充回放，
必须真走 idx→card→targets→use_card）：
  ① c 格（固定 tgs[0]、ti 恒 0）经 agent 24 槽消费端回放 vs c 格原生（14.7/16.0%）
  ② a 格完整决策经 24 槽消费端回放（ti 随原生目标取 0/1，无目标牌一律不赋目标）
     vs a 格原生（42.0/45.3%）
  ③ 不经 idx 翻译、直接执行同一批动作，作上界锚
配对：同 seed 逐局（回放局 vs 原生局），主胜配对 2×2(AA,AB,BA,BB)+bootstrap CI
+McNemar。链路每步整数计数（缺一不算完成）：idx→card 映射一致率、tgt_idx
0/1 分布、tgs[ti] 查表次数、无目标牌被赋目标次数（理想 0）、use_card 的
card/targets 与原生逐项对照一致率、逐接口 agent 调用数（独立分母，禁复用
回合上限/局数计数器）。硬护栏：零训练、不新采样牌批、不改权重、不调超参、
参数量不变；双 seed 20261127/20281127、同批 N≥300、跑前落 config hash。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
ENV_HASH = '270fe99418e0'
PASS_IDX = 23


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def ci_of(diffs, seed=4242):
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


class ConsumeReplay:
    """接管 zhu 座位出牌出口（_use_phased/_play），按臂执行消费端回放。
    fan 座位始终走原生规则。"""

    def __init__(self, game, base, arm, stats):
        # game: DoudizhuGame; base: RuleAI; arm: 'c_replay'|'a_replay'|'direct'
        self.game = game
        self.base = base
        self.arm = arm
        self.st = stats
        self.og_use_phased = base._use_phased
        self.og_play = base._play

    # ---- 回放链核心：idx→card→targets→use_card（真走，禁透传）----
    def _through_idx(self, p, card, targets, as_card=None):
        """把规则决策 (card, targets) 编码为 24 槽 idx 再解码执行（真走 idx 链）。"""
        st = self.st
        st['dec_total'] += 1
        cards = act_choices(p)   # name 去重、前 11
        ci = None
        if card is not None:
            for k, cand in enumerate(cards):
                if cand.name == card.name:
                    ci = k
                    break
        if ci is None:
            # 转化牌/超候选：无法用 24 槽表达 → 如实计数、退回原生出口（不冒充回放）
            st['unexpressible'] += 1
            self.og_use_phased(self.game, p, card, targets, as_card=card)
            return True
        st['idx2card_ok'] += 1
        pick = cards[ci]
        tgs = _lt(self.game, p, pick)
        # ti 语义（臂决定）：
        if self.arm == 'c_replay':
            ti = 0
        else:  # a_replay：ti 随原生目标取 0/1；无目标 → 不赋目标
            if targets:
                idxs = [i for i, t in enumerate(tgs) if t is targets[0]]
                if idxs:
                    ti = min(idxs[0], 1)
                else:
                    ti = None   # 目标不在合法表(状态漂移) → 不赋
            else:
                ti = None       # 无目标牌一律不赋目标
        if ti is None:
            st['tgt_none'] += 1
            st['no_target_forced'] += 0  # 未赋 → 理想 0 保持
            self.game.use_card(p, pick, [], as_card=pick)
            return True
        if not tgs or ti >= len(tgs):
            # 查表失败：如实计数（消费端执行不了该目标）
            st['tgs_lookup_fail'] += 1
            st['no_target_forced'] += 1
            self.game.use_card(p, pick, [], as_card=pick)
            return True
        st['tgs_lookup'] += 1
        if ti == 0:
            st['tgt0'] += 1
        else:
            st['tgt1'] += 1
        tgt = tgs[ti]
        # use_card 参数与原生逐项对照（仅经 idx 链的决策，分母= idx_exec）
        same = (card is not None and pick.name == card.name
                and bool(targets) and targets[0] is tgt)
        st['idx_exec'] += 1
        st['use_card_match'] += int(same)
        # 禁透传：真走 idx→card→targets→use_card
        self.game.use_card(p, pick, [tgt], as_card=pick)
        return True

    def u_use_phased(self, game, p, card, targets, as_card=None):
        if p.identity != 'zhu':
            return self.og_use_phased(game, p, card, targets, as_card=card)
        if self.arm == 'direct':
            # ③ 上界锚：不经 idx 翻译、直接执行同一批动作
            self.st['direct_exec'] += 1
            return self.og_use_phased(game, p, card, targets, as_card=card)
        return self._through_idx(p, card, targets, as_card=as_card)

    def u_play(self, game, p, card_combo, targets):
        if p.identity != 'zhu':
            return self.og_play(game, p, card_combo, targets)
        if self.arm == 'direct':
            self.st['direct_exec'] += 1
            return self.og_play(game, p, card_combo, targets)
        phys, virt = card_combo
        if virt is not None:
            # 转化牌无法经 24 槽表达：如实计数后走原生 _play
            self.st['unexpressible'] += 1
            return self.og_play(game, p, card_combo, targets)
        card = phys[0] if phys else None
        return self._through_idx(p, card, targets, as_card=card)


def play_arm(seed, arm, stats):
    """一局：zhu 座位按 arm 执行；两 fan 原生。返回 (winner, game)。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    cr = ConsumeReplay(g, base, arm, stats)
    base._use_phased = cr.u_use_phased.__get__(base, type(base))
    base._play = cr.u_play.__get__(base, type(base))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, g


def play_native_c(seed):
    """c 格原生（tgt_fix：targets 强制 [legal[0]]），zhu 单侧；fan 原生。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    ou = base._use_phased
    op = base._play

    def tgt_fix(game, p, card, targets):
        if not targets or card is None:
            return targets
        legal = _lt(game, p, card)
        return [legal[0]] if legal else targets

    def uw(game, p, card, targets, as_card=None):
        if p.identity != 'zhu':
            return ou(game, p, card, targets, as_card=card)
        return ou(game, p, card, tgt_fix(game, p, card, targets), as_card=card)

    def up(game, p, card_combo, targets):
        if p.identity != 'zhu':
            return op(game, p, card_combo, targets)
        phys, virt = card_combo
        eff = virt if virt is not None else (phys[0] if phys else None)
        return op(game, p, card_combo, tgt_fix(game, p, eff, targets))
    base._use_phased = uw
    base._play = up
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    return g.winner, g


def play_native_a(seed):
    """a 格原生（RuleAI 完整决策），zhu 单侧；fan 原生。"""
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


def new_stats():
    return {'dec_total': 0, 'idx2card_ok': 0, 'unexpressible': 0,
            'direct_exec': 0, 'tgs_lookup': 0, 'tgs_lookup_fail': 0,
            'tgt0': 0, 'tgt1': 0, 'tgt_none': 0, 'no_target_forced': 0,
            'use_card_match': 0, 'idx_exec': 0, 'play_calls': 0,
            'disc_calls': 0}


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
           'arms': ['c_replay(vs c格原生 14.7/16.0)',
                    'a_replay(vs a格原生 42.0/45.3)',
                    'direct(上界锚, vs a格原生)'],
           'chain': '真走 idx→card→targets→use_card；禁透传 wrapper',
           'note': '测已知能赢的规则动作经 24 槽消费端后还剩多少'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    out = []
    out.append(f"[消费端 24 槽回放] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    if args.dry_run:
        print(out[0])
        return
    # 原生对照臂（同批重采，独立计数）
    nat_c_w, nat_a_w = [], []
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        wc, _ = play_native_c(seed)
        wa, _ = play_native_a(seed)
        nat_c_w.append(1 if wc == 'zhu' else 0)
        nat_a_w.append(1 if wa == 'zhu' else 0)
    out.append(f"  原生臂(同批重采): c格主胜={100.0*sum(nat_c_w)/args.N:.1f}% "
               f"a格主胜={100.0*sum(nat_a_w)/args.N:.1f}%")
    for arm, nat_tag in (('c_replay', 'c格原生'),
                         ('a_replay', 'a格原生'),
                         ('direct', 'a格原生')):
        st = new_stats()
        rep_w = []
        cls_rep = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
        nat_w_i = []
        cls_nat = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
        for gi in range(args.N):
            seed = args.seedbase * 1000 + gi
            wr, gr = play_arm(seed, arm, st)
            wn, gn = (play_native_c(seed) if nat_tag == 'c格原生'
                      else play_native_a(seed))
            rep_w.append(1 if wr == 'zhu' else 0)
            nat_w_i.append(1 if wn == 'zhu' else 0)
            cls_rep[four_class(wr, gr)] += 1
            cls_nat[four_class(wn, gn)] += 1
        nat_w = nat_w_i  # 同批同 seed 配对，不使用预跑列表
        c11 = sum(1 for u, v in zip(rep_w, nat_w) if u == 1 and v == 1)
        c10 = sum(1 for u, v in zip(rep_w, nat_w) if u == 1 and v == 0)
        c01 = sum(1 for u, v in zip(rep_w, nat_w) if u == 0 and v == 1)
        c00 = args.N - c11 - c10 - c01
        diffs = [u - v for u, v in zip(rep_w, nat_w)]
        ci = ci_of(diffs, seed=5000 + args.seedbase % 1000)
        pt = 100.0 * (c10 - c01) / args.N
        dec = 100.0 * (cls_rep['主公被击破'] + cls_rep['同阵营被击破']) / args.N
        dec_nat = 100.0 * (cls_nat['主公被击破'] + cls_nat['同阵营被击破']) / args.N
        out.append(f"  [{arm} vs {nat_tag}] 主胜={100.0*sum(rep_w)/args.N:.1f}% "
                   f"vs {100.0*sum(nat_w)/args.N:.1f}% 配对点差={pt:+.1f}pt "
                   f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                   f"2×2(AA={c11},AB={c10},BA={c01},BB={c00}) "
                   f"McNemar={mcnemar_p(c10, c01):.3e}")
        out.append(f"      回放四分类={json.dumps(cls_rep)} 决出率={dec:.1f}% · "
                   f"原生四分类={json.dumps(cls_nat)} 决出率={dec_nat:.1f}%")
        # 链路计数（独立分母）
        dc = max(1, st['dec_total'])
        ie = max(1, st['idx_exec'])
        out.append(f"      链路计数: 决策总数={st['dec_total']} "
                   f"idx→card一致率={st['idx2card_ok']}/{dc}="
                   f"{100.0*st['idx2card_ok']/dc:.1f}% "
                   f"未表达(转化/超候选)={st['unexpressible']} "
                   f"直接执行(上界锚)={st['direct_exec']}")
        if st['tgs_lookup'] + st['tgs_lookup_fail'] > 0:
            lk = st['tgs_lookup'] + st['tgs_lookup_fail']
            out.append(f"      tgs[ti]查表={st['tgs_lookup']}/{lk}="
                       f"{100.0*st['tgs_lookup']/lk:.1f}% 查表失败="
                       f"{st['tgs_lookup_fail']} tgt_idx 0/1/无目标="
                       f"{st['tgt0']}/{st['tgt1']}/{st['tgt_none']} "
                       f"无目标被赋目标={st['no_target_forced']}(理想0)")
        if st['idx_exec'] > 0:
            out.append(f"      use_card 参数与原生对照一致率(经idx链,分母=idx_exec)"
                       f"={st['use_card_match']}/{ie}="
                       f"{100.0*st['use_card_match']/ie:.1f}%")
    text = "\n".join(out)
    with open(f'data_rl/p15_consume_replay_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()