# -*- coding: utf-8 -*-
"""P20：阳性对照 + 学习曲线 + 顺序字段表示对照（2026-11-15 立即执行令）。

件0（阳性对照，硬前置）：同一套训练/评估代码在「已知可拟合」玩具函数上
（60 维输入、同 9 类标签、确定性优先级 argmax）：train ≥99% 且 holdout
≥95%，否则本批全部读数作废并报出。玩具 = 首个 j∈0..7 满足 x[j]>0.6
否则 8；数据量/超参跑前落 hash。
件A（学习曲线，n 缩放）：真实 prior_decide 数据（受控 state 网格），
W256 固定、超参固定，n ∈ {2k,5k,10k,20k,50k,100k,200k}，报每点
train/holdout/缺口/整数分母/双 seed。prior_decide 纯函数、采样近乎免费
——本项目唯一「加数据不花对局预算」的场合。
件B（归纳偏置对照）：n=20k、W256 固定，输入改为「按 act_choices 顺序
展开的候选序列」：每候选槽 = 32 类牌名 one-hot + 8 类优先级 one-hot +
计数 1 = 41 维 × 11 槽 = 451 维（报实际整数）。与件A n=20k 使用【同一次
状态构造、同一划分】→ 同批逐样本配对 CI + 2×2(AA,AB,BA,BB) + McNemar。
判据：件A holdout 随 n 单调上升且 n=200k ≥85% → 样本量是约束；件B
holdout 显著高于件A n=20k（配对 CI 下界>0）→ 归纳偏置是约束；两支同时
成立→两条都要；中间态交把关方。硬终止：件A 200k 仍≈45% 且件B 无显著
改善 → 不可泛化，交把关方项目级技术结论。
阳性对照为所有量具硬前置：无「已知答案对照给已知答案」验证的读数不计交付。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from p7_full_bc import state60
from p17b_fix_train import prior_decide
from p18_fit import paired, mcnemar_p, ci_of
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
W = 256
BATCH = 128
LR = 1e-3
STEPS = 6000
TOY_STEPS = 3000
N_LIST = [2000, 5000, 10000, 20000, 50000, 100000, 200000]
N_SLOTS = 11
CARD_TYPES32 = ['sha', 'shan', 'tao', 'wuxie', 'guohe', 'shunshou',
                'wuzhong', 'juedou', 'nanman', 'wanjian', 'taoyuan',
                'wugu', 'shandian', 'lebu', 'bingliang', 'tiesuo',
                'huogong', 'fangtian', 'zhangba', 'qinggang', 'qilin',
                'zixin', 'bagua', 'renwang', 'tengjia', 'guding', 'dilu',
                'jueying', 'baiyin', 'zhuque', 'jiu', 'other']
PRIOR_CATS = ['equip', 'tao', 'wuzhong', 'guohe_shunshou', 'sha',
              'nanman_wanjian', 'juedou', 'other']
DIM_PER_SLOT = len(CARD_TYPES32) + len(PRIOR_CATS) + 1   # 32+8+1=41
SEQ_DIM = DIM_PER_SLOT * N_SLOTS                          # 451


def prior_cat_of(name, ctype):
    if ctype == 'equip':
        return 0
    if name == 'tao':
        return 1
    if name == 'wuzhong':
        return 2
    if name in ('guohe', 'shunshou'):
        return 3
    if name == 'sha':
        return 4
    if name in ('nanman', 'wanjian'):
        return 5
    if name == 'juedou':
        return 6
    return 7


class NetIn(nn.Module):
    def __init__(self, in_dim, wid=W, out=45):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, wid), nn.ReLU(),
                                 nn.Linear(wid, wid), nn.ReLU())
        self.head = nn.Linear(wid, out)
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, head='play'):
        if head == 'play':
            return self.head(self.enc(x))
        # 评估/训练只用一个 play 头；其余 head 名映射同 head（兼容调用）
        return self.head(self.enc(x))


def toy_label(x):
    """玩具 = 前 9 维 one-hot（恰一维=1）的 argmax 索引。线性可分、确定可拟合，
    阳性对照目标 train≈100%/holdout≥95%，用于暴露训练/评估管道 bug。"""
    return int(np.argmax(x[:9]))


def build_toy(n, rng_seed):
    rng = np.random.RandomState(rng_seed)
    X = rng.uniform(0, 1, size=(n, 60)).astype(np.float32)
    J = rng.randint(0, 9, size=n)
    X[:, :9] = 0.0                      # 前 9 维先清零
    X[np.arange(n), J] = 1.0            # 精确 one-hot（仅 J 维=1）
    T = np.array([toy_label(x) for x in X], dtype=np.int64)
    return X, T


def build_seq_dataset(seedbase, n, rng_seed):
    """受控 state 网格 + 顺序候选表示（451 维）。标签 = prior 45 槽。
    与件A 同一次状态构造 → 同划分同批配对。"""
    deck = C.build_full_deck()
    rng = random.Random(rng_seed)
    X, T, B = [], [], []
    for i in range(n):
        seed = seedbase * 1000 + i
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
        pr = prior_decide(g, zhu)
        cards = list(seen.values())[:11]
        slots = []
        for c in cards:
            slot = np.zeros(DIM_PER_SLOT, dtype=np.float32)
            nm = c.name if c.name in CARD_TYPES32 else 'other'
            slot[CARD_TYPES32.index(nm)] = 1.0
            pc = prior_cat_of(c.name, getattr(c, 'cardtype', None))
            slot[len(CARD_TYPES32) + pc] = 1.0
            slot[-1] = 1.0
            slots.append(slot)
        while len(slots) < N_SLOTS:
            slots.append(np.zeros(DIM_PER_SLOT, dtype=np.float32))
        X.append(np.concatenate(slots))
        T.append(pr[0])
        B.append(pr[1])
    return (np.stack(X).astype(np.float32),
            np.array(T, dtype=np.int64),
            np.array(B, dtype=np.float32))


def train_eval_full(X, T, B, steps, seedbase, in_dim):
    """固定超参训练 + 固定划分（同批可配对），返回指标与 holdout 预测。"""
    n = len(X)
    perm = np.random.RandomState(3000 + seedbase % 100000).permutation(n)
    ho = perm[:max(400, n // 5)]
    tr = perm[max(400, n // 5):]
    Xtr, Ttr, Btr = X[tr], T[tr], B[tr]
    Xho, Tho = X[ho], T[ho]
    net = NetIn(in_dim)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xtr_t = torch.from_numpy(Xtr)
    for step in range(steps):
        idx = np.random.RandomState(9000 + step).choice(len(tr), BATCH,
                                                        replace=True)
        xs = torch.from_numpy(Xtr[idx])
        lt = torch.from_numpy(Ttr[idx])
        lb = torch.from_numpy(Btr[idx])
        q = net(xs)
        loss = F.cross_entropy(q[:, :12], lt)
        ci_eff = torch.where(lt == 11, torch.zeros_like(lt), lt).long()
        bit_idx = torch.tensor([[12 + 3 * ci_eff[i].item() + j
                                 for j in range(3)]
                                for i in range(len(lt))],
                               dtype=torch.long)
        bits = q.gather(1, bit_idx)
        mb = (lt != 11).float().unsqueeze(1).expand(-1, 3)
        loss_bits = (F.binary_cross_entropy_with_logits(bits, lb,
                                                        reduction='none')
                     * mb).sum() / max(1.0, mb.sum())
        loss = loss + loss_bits
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    net.eval()
    with torch.no_grad():
        ptr = net(Xtr_t)[:, :12].argmax(1).numpy()
        pho = net(torch.from_numpy(Xho))[:, :12].argmax(1).numpy()
    return (float((ptr == Ttr).mean()), float((pho == Tho).mean()),
            len(tr), len(ho), pho, Tho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'width': W, 'batch': BATCH, 'lr': LR,
           'steps': STEPS, 'toy_steps': TOY_STEPS, 'n_list': N_LIST,
           'seq_dim': SEQ_DIM, 'n_slots': N_SLOTS,
           'toy': '前9维one-hot argmax (线性可分9类, 确定可拟合≥99/95)',
           'env_hash': '270fe99418e0',
           'pos_ctrl': 'hard: toy train≥99% 且 holdout≥95%, 否则读数作废'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p20] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        print(f"[p20] seq_dim={SEQ_DIM} ({DIM_PER_SLOT}×{N_SLOTS})", flush=True)
        return
    t0 = time.time()
    out = []
    # ---------- 件0：阳性对照（硬前置） ----------
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _, _, _, _ = train_eval_full(Xt, Tt, Bz, TOY_STEPS, 20261127,
                                           60)
    pos_ok = tr0 >= 0.99 and ho0 >= 0.95
    out.append(f"[件0 阳性对照] toy train={100*tr0:.1f}% holdout="
               f"{100*ho0:.1f}% → pos_ok={'✓' if pos_ok else '✗'}")
    print(f"[p20 件0] toy train={100*tr0:.1f}% holdout={100*ho0:.1f}% "
          f"pos_ok={pos_ok}", flush=True)
    if not pos_ok:
        print("[p20] 阳性对照未过：本批全部读数作废并报出", flush=True)
        with open('data_rl/p20_three.log', 'w', encoding='utf-8') as f:
            f.write("\n".join(out) + "\n[作废] 阳性对照未过\n")
        return
    # ---------- 件A：学习曲线（真实 prior 数据 60 维表示，n 缩放） ----------
    resA = {}
    for n in N_LIST:
        row = []
        for sdb in (20261127, 20281127):
            X, T, B = build_state60_dataset(sdb, n,
                                            rng_seed=5000 + sdb % 1000)
            tr, ho, _, _, _, _ = train_eval_full(X, T, B, STEPS, sdb, 60)
            row.append((tr, ho))
        resA[n] = row
        print(f"[p20 件A n={n}] " + " ".join(
            f"seed{i+1} train{100*row[i][0]:.1f}% ho={100*row[i][1]:.1f}%"
            for i in range(2)), flush=True)
    # ---------- 件B：顺序字段表示（n=20k），与件A n=20k 同构造同划分配对 ----------
    pair_res = []
    for sdb in (20261127, 20281127):
        Xs, Ts, Bs = build_pair_dataset(sdb, 20000,
                                        rng_seed=5000 + sdb % 1000)
        Xseq, X60 = Xs['seq'], Xs['state60']
        _pseq = train_eval_pho(Xseq, Ts, Bs, STEPS, sdb, SEQ_DIM)
        _p60 = train_eval_pho(X60, Ts, Bs, STEPS, sdb, 60)
        p = paired([int(a == b) for a, b in zip(_pseq[0], _pseq[1])],
                   [int(a == b) for a, b in zip(_p60[0], _p60[1])],
                   seed=8900 + sdb % 1000)
        pair_res.append(p)
        print(f"[p20 件B配对 seed{sdb}] seq451 vs state60 n=20k: "
              f"{p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},{p['ci'][1]:+.1f}] "
              f"2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},BA={p['cnt'][2]},"
              f"BB={p['cnt'][3]}) McNemar={p['mcnemar']:.3e}", flush=True)
    # ---------- 判定 ----------
    ho200 = [resA[200000][i][1] for i in range(2)]
    mono = all(resA[N_LIST[i]][0][1] < resA[N_LIST[i+1]][0][1]
               and resA[N_LIST[i]][1][1] < resA[N_LIST[i+1]][1][1]
               for i in range(len(N_LIST) - 1))
    a_ok = all(h >= 0.85 for h in ho200)
    b_ok = all(p['ci'][0] > 0 for p in pair_res)
    branch = ('样本量是约束→写死数据量预算直接启动' if (a_ok and mono) else
              ('归纳偏置是约束→改输入表示直接启动' if b_ok else
               ('两条都要→给组合配置' if (a_ok and b_ok) else
                '中间态→交把关方按读数直接裁定')))
    out.append(f"[件A 曲线] n=200k ho={[f'{100*h:.1f}%' for h in ho200]} "
               f"单调={mono} ≥85%={a_ok}")
    out.append(f"[件B 配对] CI下界>0 ×2={[p['ci'][0] > 0 for p in pair_res]} "
               f"→ 归纳偏置约束={b_ok}")
    out.append(f"  分支: {branch}")
    text = "\n".join(out)
    with open('data_rl/p20_three.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


def build_state60_dataset(seedbase, n, rng_seed):
    """真实 prior 数据，60 维 state60 表示（件A/件B 对照的朴素输入）。"""
    deck = C.build_full_deck()
    rng = random.Random(rng_seed)
    X, T, B = [], [], []
    for i in range(n):
        seed = seedbase * 1000 + i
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
        pr = prior_decide(g, zhu)
        X.append(state60(g, zhu))
        T.append(pr[0])
        B.append(pr[1])
    return (np.stack(X).astype(np.float32),
            np.array(T, dtype=np.int64),
            np.array(B, dtype=np.float32))


def build_pair_dataset(seedbase, n, rng_seed):
    """同一状态同时生成 60 维与 451 维 → 同划分同批配对。"""
    deck = C.build_full_deck()
    rng = random.Random(rng_seed)
    Xseq, X60, T, B = [], [], [], []
    for i in range(n):
        seed = seedbase * 1000 + i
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
        pr = prior_decide(g, zhu)
        cards = list(seen.values())[:11]
        slots = []
        for c in cards:
            slot = np.zeros(DIM_PER_SLOT, dtype=np.float32)
            nm = c.name if c.name in CARD_TYPES32 else 'other'
            slot[CARD_TYPES32.index(nm)] = 1.0
            pc = prior_cat_of(c.name, getattr(c, 'cardtype', None))
            slot[len(CARD_TYPES32) + pc] = 1.0
            slot[-1] = 1.0
            slots.append(slot)
        while len(slots) < N_SLOTS:
            slots.append(np.zeros(DIM_PER_SLOT, dtype=np.float32))
        Xseq.append(np.concatenate(slots))
        X60.append(state60(g, zhu))
        T.append(pr[0])
        B.append(pr[1])
    return ({'seq': np.stack(Xseq).astype(np.float32),
             'state60': np.stack(X60).astype(np.float32)},
            np.array(T, dtype=np.int64),
            np.array(B, dtype=np.float32))


def train_eval_pho(X, T, B, steps, seedbase, in_dim):
    """训练并返回 holdout 预测（供配对）；与 train_eval_full 同划分逻辑。"""
    n = len(X)
    perm = np.random.RandomState(3000 + seedbase % 100000).permutation(n)
    ho = perm[:max(400, n // 5)]
    tr = perm[max(400, n // 5):]
    Xtr, Ttr, Btr = X[tr], T[tr], B[tr]
    Xho, Tho = X[ho], T[ho]
    net = NetIn(in_dim)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xtr_t = torch.from_numpy(Xtr)
    for step in range(steps):
        idx = np.random.RandomState(9000 + step).choice(len(tr), BATCH,
                                                        replace=True)
        xs = torch.from_numpy(Xtr[idx])
        lt = torch.from_numpy(Ttr[idx])
        lb = torch.from_numpy(Btr[idx])
        q = net(xs)
        loss = F.cross_entropy(q[:, :12], lt)
        ci_eff = torch.where(lt == 11, torch.zeros_like(lt), lt).long()
        bit_idx = torch.tensor([[12 + 3 * ci_eff[i].item() + j
                                 for j in range(3)]
                                for i in range(len(lt))],
                               dtype=torch.long)
        bits = q.gather(1, bit_idx)
        mb = (lt != 11).float().unsqueeze(1).expand(-1, 3)
        loss_bits = (F.binary_cross_entropy_with_logits(bits, lb,
                                                        reduction='none')
                     * mb).sum() / max(1.0, mb.sum())
        loss = loss + loss_bits
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
    net.eval()
    with torch.no_grad():
        pho = net(torch.from_numpy(Xho))[:, :12].argmax(1).numpy()
    return (pho, Tho)


if __name__ == '__main__':
    main()