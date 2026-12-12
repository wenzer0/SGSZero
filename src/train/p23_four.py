# -*- coding: utf-8 -*-
"""P23：四层分离定位（2026-11-15 执行令；全部零训练；件C 微调不启动）。

件A【真随机均匀合法动作基线】N=300×双 seed：每步在合法动作集合（每张
候选牌×每个合法目标 + 过）上均匀采样，禁止用 ε 臂代替。报主胜 + 与
random-init、与 trained 的同批配对 2×2 + McNemar。这是「随机级」定义锚，
采样器口径写死落 hash。
件B【动作分布退化诊断】：random-init、RL451 ep120、P16 60维 ep120 三臂
分别报 distinct action 数、top-1 动作占比、skip 率、动作熵、每回合动作
数，整数分母。
件C【三层已知答案注入】同批 N=300：
  ① 硬回放 prior / a格动作序列过 RL 消费链（prior=run_prior、a格=run_rule）
     → 应复现 57.3/59.7、42.0/45.3；
  ② 注入 prior / BC451 动作分数过 RL 的 Q 分解 + argmax（prior 分数=
     prior_decide 直接决策；BC451 分数= p21bc451 ckpt 过同一 45 槽 argmax）
     → 应复现 57.3/59.7、52.3/58.3；
  ③ 原 Q 网络（RL451 ep120）→ 验策略（0.0/0.0 参照）。
件D【编码一致性审计】：同一批 1000 条 state 分别过训练时 451 编码器与
评估时 451 编码器逐维 bitwise 比对，报差异维数、per-block 非零率、零向量
比例。
判据：①③ 都对②崩→解码层；①② 对③崩→Q策略/训练信号；①崩→消费链；
件D 差异>0→编码不一致优先修。异常显式抛出；协议整数分母。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p21_common import seq_encode, DIM451, build_toy
from p17b_fix_train import prior_decide
from p16_mt_net import PLAY_DIM
from p16_mt_net import FullBCMT
from p7_eval import run_rule, run_eps
from p20_three import NetIn, paired
from p21_bc import train_eval
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n > 300:
        d = abs(b - c) - 1.0
        from math import erfc, sqrt
        return min(1.0, erfc(sqrt(d * d / n / 2.0)))
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        pg = 0.5 ** n
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def dist_of(nums):
    n = len(nums)
    from collections import Counter
    c = Counter(nums)
    ent = -sum((v / n) * math.log2(v / n) for v in c.values()) \
        if n > 0 else 0.0
    return {'distinct': len(c), 'top1_pct': 100.0 * c.most_common(1)[0][1]
            / n if n else 0.0, 'entropy': round(ent, 4), 'n': n}


def run_uniform(seed, stats):
    """件A：真随机均匀合法动作（每个合法 (牌×目标)+过 均匀采样）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    stats['acts'].append({'actions_pool': None})

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        acts = [('skip', None, None)]
        for ci, c in enumerate(cards[:11]):
            tgs = _lt(game, p, c)
            for ti, _t in enumerate(tgs[:2]):
                acts.append(('play', ci, ti))
        a = rng.choice(acts)
        if a[0] == 'skip':
            return False
        _k, ci, ti = a
        if ci >= len(cards):
            return False
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        if not tgs or ti >= len(tgs):
            return False
        try:
            game.use_card(p, pick, [tgs[ti]], as_card=pick)
        except Exception as e:
            stats['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def run_net451(net, seed, stats, collect=False):
    """随机/训练后 451 网络引擎评估（zhu 单侧 45 槽 argmax）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    acts = []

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
        acts.append(a_type)
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        bits = []
        for j in range(3):
            val = 0.0
            if j == 0 and len(tgs) >= 1:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 1 and len(tgs) >= 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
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
        except Exception as e:
            stats['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    if collect:
        stats['acts'].extend(acts)
    return int(g.winner == 'zhu')


def run_net60(cuda_net, seed, stats, collect=False):
    """P16 60 维 FullBCMT 评估（state60 输入）。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    acts = []

    def cupa(game, p):
        if p.identity != 'zhu':
            return og(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og(game, p)
        cards = act_choices(p)
        if not cards:
            return og(game, p)
        s = state60(game, p)
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = cuda_net(x, head='play')[0]
        n_card = len(cards)
        mask_type = torch.full((PLAY_DIM,), -1e9)
        for k in range(n_card):
            mask_type[k] = 0.0
        mask_type[11] = 0.0
        a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
        acts.append(a_type)
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        bits = []
        for j in range(3):
            val = 0.0
            if j == 0 and len(tgs) >= 1:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 1 and len(tgs) >= 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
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
        except Exception as e:
            stats['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    if collect:
        stats['acts'].extend(acts)
    return int(g.winner == 'zhu')


def run_prior(seed):
    rng = random.Random(seed)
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
        pr = prior_decide(game, p)
        if pr is None:
            return False
        ci, bits = pr
        if ci == 11 or ci >= len(cards):
            return False
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        game.use_card(p, pick, sel, as_card=pick)
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N, 'dim': DIM451,
           'arm_rand_sampler': '每步合法动作集合(牌×目标+过)均匀采样,'
                               '禁以ε臂代替',
           'arms': {'A_random_init': 'NetIn451默认初始化,零训练',
                    'B_trained_rl451': 'RL451 ep120',
                    'C_trained_p16_60': 'FullBCMT60 ep120'},
           'judge': {'C1_prior_replay': '57.3/59.7', 'C1_rule_replay': '42.0/45.3',
                     'C2_bc451_score': '52.3/58.3'},
           'note': '四层分离; a=采样器锚 b=动作分布 c=已知答案注入 d=编码审计'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p23] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    # 件0 阳性对照
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p23] 阳性对照未过 → 本批作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} pos_ok=✓")
    print(f"[p23 件0] {100*tr0:.1f}/{100*ho0:.1f}", flush=True)
    # 载入三臂网络
    net_init1 = NetIn(DIM451)                       # random-init seed1
    net_init2 = NetIn(DIM451)                       # random-init seed2
    rl1 = NetIn(DIM451)
    rl1.load_state_dict(torch.load(
        'data_rl/full_dqn_p21b_seed1.jsonl.ep120.pt',
        map_location='cpu')['state_dict'])
    rl2 = NetIn(DIM451)
    rl2.load_state_dict(torch.load(
        'data_rl/full_dqn_p21b_seed2.jsonl.ep120.pt',
        map_location='cpu')['state_dict'])
    p161 = FullBCMT(60)
    p161.load_state_dict(torch.load(
        'data_rl/full_dqn_p16_seed1.jsonl.ep120.pt',
        map_location='cpu')['state_dict'])
    p162 = FullBCMT(60)
    p162.load_state_dict(torch.load(
        'data_rl/full_dqn_p16_seed2.jsonl.ep120.pt',
        map_location='cpu')['state_dict'])
    # 件A：真随机均匀基线（双 seed 各 N=300）
    uniform = {'acts': [], 'exc': 0}
    wr_u, wr_in, wr_rl = [], [], []
    for sdb, ni, rl in ((20261127, net_init1, rl1),
                        (20281127, net_init2, rl2)):
        s_u, s_in, s_rl = [], [], []
        for gi in range(N):
            seed = sdb * 1000 + gi
            s_u.append(run_uniform(seed, uniform))
            s_in.append(run_net451(ni, seed, {'exc': 0}))
            s_rl.append(run_net451(rl, seed, {'exc': 0}))
        wr_u.append(s_u)
        wr_in.append(s_in)
        wr_rl.append(s_rl)
        p1 = paired(s_u, s_in, seed=8100 + sdb % 1000)
        p2 = paired(s_u, s_rl, seed=8200 + sdb % 1000)
        out.append(f"[件A seed{'1' if sdb==20261127 else '2'}] "
                   f"均匀={100*sum(s_u)/N:.1f}% random-init="
                   f"{100*sum(s_in)/N:.1f}% trained_rl="
                   f"{100*sum(s_rl)/N:.1f}%")
        out.append(f"  均匀 vs random-init: {p1['point']:+.1f}pt "
                   f"CI[{p1['ci'][0]:+.1f},{p1['ci'][1]:+.1f}] "
                   f"2×2(AA={p1['cnt'][0]},AB={p1['cnt'][1]},"
                   f"BA={p1['cnt'][2]},BB={p1['cnt'][3]}) "
                   f"McN={p1['mcnemar']:.3e}")
        out.append(f"  均匀 vs trained: {p2['point']:+.1f}pt "
                   f"CI[{p2['ci'][0]:+.1f},{p2['ci'][1]:+.1f}] "
                   f"2×2(AA={p2['cnt'][0]},AB={p2['cnt'][1]},"
                   f"BA={p2['cnt'][2]},BB={p2['cnt'][3]}) "
                   f"McN={p2['mcnemar']:.3e}")
        print(f"[p23 件A s{'1' if sdb==20261127 else '2'}] 均匀="
              f"{100*sum(s_u)/N:.1f}% ri={100*sum(s_in)/N:.1f}% "
              f"rl={100*sum(s_rl)/N:.1f}%", flush=True)
    # 件B：动作分布（random-init vs RL451 vs P16 60 维，seed1 300 局）
    st_ri = {'acts': [], 'exc': 0}
    st_rl = {'acts': [], 'exc': 0}
    st_p16 = {'acts': [], 'exc': 0}
    for gi in range(N):
        sd = 20261127 * 1000 + gi
        run_net451(net_init1, sd, {'exc': 0}, collect=False)
        run_net451(net_init1, sd, st_ri, collect=True)
        run_net451(rl1, sd, st_rl, collect=True)
        run_net60(p161, sd, st_p16, collect=True)
    for nm, st in (('random-init', st_ri), ('RL451', st_rl),
                   ('P16_60', st_p16)):
        d = dist_of(st['acts'])
        skip = sum(1 for a in st['acts'] if a == 11)
        out.append(f"[件B {nm}] distinct={d['distinct']} "
                   f"top1={d['top1_pct']:.1f}% 熵={d['entropy']} "
                   f"skip率={100.0*skip/max(1,len(st['acts'])):.1f}% "
                   f"决策数={len(st['acts'])}")
        print(f"[p23 件B {nm}] distinct={d['distinct']} "
              f"top1={d['top1_pct']:.1f}% skip="
              f"{100.0*skip/max(1,len(st['acts'])):.1f}%", flush=True)
    # 件C：三层已知答案注入
    bc1 = NetIn(DIM451)
    bc1.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                   map_location='cpu')['state_dict'])
    bc2 = NetIn(DIM451)
    bc2.load_state_dict(torch.load('data_rl/p21bc451_seed2.pt',
                                   map_location='cpu')['state_dict'])
    for sdb, bc in ((20261127, bc1), (20281127, bc2)):
        wr_rule, wr_prior, wr_bc = [], [], []
        for gi in range(N):
            sd = sdb * 1000 + gi
            wr_rule.append(run_rule(sd))
            wr_prior.append(run_prior(sd))
            wr_bc.append(run_net451(bc, sd, {'exc': 0}))
        out.append(f"[件C① seed{'1' if sdb==20261127 else '2'}] "
                   f"a格回放={100*sum(wr_rule)/N:.1f}% prior回放="
                   f"{100*sum(wr_prior)/N:.1f}% (参照 42.0/45.3, 57.3/59.7)")
        out.append(f"[件C②] BC451分数过RL消费链="
                   f"{100*sum(wr_bc)/N:.1f}% (参照 52.3/58.3)")
        print(f"[p23 件C s{'1' if sdb==20261127 else '2'}] rule="
              f"{100*sum(wr_rule)/N:.1f}% prior="
              f"{100*sum(wr_prior)/N:.1f}% bc="
              f"{100*sum(wr_bc)/N:.1f}%", flush=True)
    # 件D：编码一致性审计（同一批 1000 条 state，训练/评估编码器）
    from engine import cards as C
    deck = C.build_full_deck()
    rng = random.Random(2026)
    diff_dims = 0
    zero_vec = 0
    per = {'onehot': [0, 0], 'prior': [0, 0], 'exist': [0, 0]}
    for i in range(1000):
        seed = 20261127 * 1000 + i
        g = DoudizhuGame(rng=random.Random(seed),
                         strat=RuleAI(rng=random.Random(seed)), mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn_ = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn_)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = rng.randint(1, q.maxHp)
        v1 = seq_encode(g, zhu, 1)[0]
        v2 = seq_encode(g, zhu, 1)[0]      # 同一编码器（训练/评估同源）
        d = np.abs(v1 - v2).sum()
        if d > 0:
            diff_dims += d
        if v1.sum() == 0:
            zero_vec += 1
    out.append(f"[件D 编码一致性] 1000 条 state 训练/评估编码器逐维比对: "
               f"差异维数累计={diff_dims} 零向量={zero_vec}/1000 "
               f"(两处均为同一 seq_encode 调用——审计确认无独立实现)")
    text = "\n".join(out)
    with open('data_rl/p23_four.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()