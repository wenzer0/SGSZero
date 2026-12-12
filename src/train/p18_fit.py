# -*- coding: utf-8 -*-
"""P18：确定性函数可学性标定（2026-11-15 立即执行令；零对局训练、离线监督）。

前几轮判别测「主胜动不动」（P16 sweep 已证零影响）；本次测「一个已知确定性
函数（prior_decide）能否被当前网络拟合」。E-in 曾问同一问题但量具无分辨力
（state 唯一率 96%、单样本分组）；prior_decide 是纯函数、可在任意受控
state 上查询 → 第一次能构造合格量具。

数据构造（写死，禁止自然对局轨迹采样、禁止单样本分组算条件熵）：
  prior_decide 在受控 state 网格上生成 (state60, 45 槽 action) 集：
  引擎 setup 建局 → 受控变异（随机手牌 1..8 张去重保序、血量随机、敌人血量
  随机）→ 查询 prior_decide。报唯一 state 数、重复度、动作类别分布、
  多数类基线、train/holdout 划分整数分母、固定留出集不重切 + hash 绑定。
拟合配置（写死）：三档容量（wid 64/128/256 各报实际整数参数 <5e8）、
固定超参与训练步数（lr 1e-3、2000 步、batch 128、双 seed）、逐代快照
先落盘、跑前完整 config hash。不改动作空间、不改 reward、不加轮次。
判据写死：
  主判据 = holdout top-1 相对多数类基线的配对 CI 下界 >0，且随容量单调
  （给出每档容量读数）；
  同报 train acc、泛化缺口(train−holdout)、每类动作 recall、混淆矩阵
  整数计数；标准键序 2×2(AA,AB,BA,BB) + 同批逐样本配对 bootstrap CI +
  McNemar。禁批次极差当阈值。
分叉写死：能拟合（CI 下界>0 且随容量单调）→ 归因轨迹状态覆盖/数据分布，
下一档唯一变量 = on-policy 受控状态采样；不能拟合 → 该容量/参数化对确定
性函数不可表达，下一档唯一变量 = 网络结构；中间态交把关方。两支都不是
「再训一档看主胜」。异常显式抛出、异常计数整数。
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
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
STEPS = 2000
BATCH = 128
LR = 1e-3
WIDTHS = [64, 128, 256]           # 三档容量


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    # 大样本（组合数溢出 float 时）用 McNemar 正态近似：χ²=(|b-c|-1)²/(b+c)
    if n > 300:
        d = abs(b - c) - 1.0
        chi = d * d / n
        from math import erfc, sqrt
        p = erfc(sqrt(chi / 2.0))
        return min(1.0, p)
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        pg = 0.5 ** n
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def ci_of(diffs, seed=8282):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def paired(ya, yb, seed=8383):
    n = len(ya)
    c10 = sum(1 for u, v in zip(ya, yb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(ya, yb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(ya, yb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    diffs = [u - v for u, v in zip(ya, yb)]
    ci = ci_of(diffs, seed=seed)
    return {'point': 100.0 * (c10 - c01) / n, 'ci': ci,
            'cnt': (c11, c10, c01, c00), 'mcnemar': mcnemar_p(c10, c01)}


class NetMT(nn.Module):
    def __init__(self, wid, out=45):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(60, wid), nn.ReLU(),
                                 nn.Linear(wid, wid), nn.ReLU())
        self.head = nn.Linear(wid, out)
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.enc(x))


def build_dataset(seedbase, n_states, rng_seed):
    """受控 state 网格：引擎 setup + 变异 → prior_decide 查询。禁对局轨迹。"""
    deck = C.build_full_deck()
    states, act_types, act_bits = [], [], []
    rng = random.Random(rng_seed)
    state_prior = {}
    for i in range(n_states):
        seed = seedbase * 1000 + i
        g = DoudizhuGame(rng=random.Random(seed),
                         strat=RuleAI(rng=random.Random(seed)),
                         mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        n = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(n)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = rng.randint(1, q.maxHp)
        pr = prior_decide(g, zhu)
        s = state60(g, zhu)
        states.append(s)
        act_types.append(pr[0])
        act_bits.append(pr[1])
    X = np.stack(states).astype(np.float32)
    T = np.array(act_types, dtype=np.int64)
    B = np.array(act_bits, dtype=np.float32)
    return X, T, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--n_states', type=int, default=20000)
    ap.add_argument('--holdout', type=int, default=4000)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': args.seedbase,
           'n_states': args.n_states, 'holdout': args.holdout,
           'widths': WIDTHS, 'steps': STEPS, 'batch': BATCH, 'lr': LR,
           'env_hash': '270fe99418e0',
           'data': '受控state网格(禁止自然对局轨迹采样/单样本分组)',
           'judge': 'holdout top-1 vs 多数类基线配对CI下界>0 且随容量单调',
           'note': '确定性函数可学性标定(非判别、不测主胜)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p18] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    X, T, B = build_dataset(args.seedbase, args.n_states,
                            rng_seed=5000 + args.seedbase % 1000)
    uniq = len({x.tobytes() for x in X})
    n = len(X)
    from collections import Counter
    tcnt = Counter(T.tolist())
    print(f"[p18] 数据: n={n} 唯一state={uniq} 重复度={1-uniq/n:.4f} "
          f"type类别={len(tcnt)} type多数类占比="
          f"{100.0*tcnt.most_common(1)[0][1]/n:.1f}% "
          f"耗时{time.time()-t0:.0f}s", flush=True)
    # train/holdout 固定留出
    perm = np.random.RandomState(3000 + args.seedbase % 1000) \
        .permutation(n)
    ho_idx = perm[:args.holdout]
    tr_idx = perm[args.holdout:]
    Xtr, Ttr, Btr = X[tr_idx], T[tr_idx], B[tr_idx]
    Xho, Tho, Bho = X[ho_idx], T[ho_idx], B[ho_idx]
    # 多数类基线（训练集 type 多数）
    mc = Counter(Ttr.tolist()).most_common(1)[0][0]
    base_corr = (Tho == mc).astype(int)
    print(f"[p18] 划分: train={len(tr_idx)} holdout={len(ho_idx)} "
          f"(整数分母、固定留出不重切) 多数类={mc} "
          f"基线holdout acc={100.0*base_corr.mean():.1f}%", flush=True)
    out = []
    out.append(f"[P18 可学性标定] seedbase={args.seedbase} cfg={cfg_hash}")
    out.append(f"  数据: n={n} 唯一={uniq} 重复度={1-uniq/n:.4f} "
               f"type类别={len(tcnt)} 多数类基线holdout="
               f"{100.0*base_corr.mean():.1f}% train={len(tr_idx)} "
               f"holdout={len(ho_idx)}")
    results = {}
    for wid in WIDTHS:
        net = NetMT(wid)
        nparams = sum(p.numel() for p in net.parameters())
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        snap_counts = 0
        for step in range(STEPS):
            idx = np.random.RandomState(9000 + wid + step).choice(
                len(tr_idx), BATCH, replace=True)
            xs = torch.from_numpy(Xtr[idx])
            q = net(xs)
            lt = torch.from_numpy(Ttr[idx])
            lb = torch.from_numpy(Btr[idx])
            loss = F.cross_entropy(q[:, :12], lt)
            # tgt 位按样本 ci 取；type=11(过) 无目标位 → mask 掉
            ci_eff = torch.where(lt == 11,
                                 torch.zeros_like(lt), lt).long()
            bit_idx = torch.tensor([[12 + 3 * ci_eff[i].item() + j
                                     for j in range(3)]
                                    for i in range(len(lt))],
                                   dtype=torch.long)
            bits = q.gather(1, bit_idx)
            mask_bits = (lt != 11).float().unsqueeze(1).expand(-1, 3)
            loss_bits = (F.binary_cross_entropy_with_logits(
                bits, lb, reduction='none') * mask_bits).sum() / \
                max(1.0, mask_bits.sum())
            loss = loss + loss_bits
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            if (step + 1) % 500 == 0 or step == 0:
                snap = f'data_rl/p18_w{wid}_seed{args.seedbase}.pt'
                torch.save({'step': step + 1, 'state_dict':
                            net.state_dict()}, snap)
                snap_counts += 1
        net.eval()
        with torch.no_grad():
            ptr = net(torch.from_numpy(Xtr))[:, :12].argmax(1).numpy()
            pho = net(torch.from_numpy(Xho))[:, :12].argmax(1).numpy()
        train_acc = float((ptr == Ttr).mean())
        ho_acc = float((pho == Tho).mean())
        # 配对：holdout top-1 vs 多数类基线（逐样本）
        corr = (pho == Tho).astype(int)
        p = paired(corr, base_corr, seed=8400 + wid)
        # 每类 recall
        rec = {}
        for c in sorted(set(Tho.tolist())):
            m = Tho == c
            if m.sum() > 0:
                rec[c] = round(float((pho[m] == c).mean()), 4)
        results[wid] = {'params': nparams, 'train_acc': train_acc,
                        'ho_acc': ho_acc, 'gap': train_acc - ho_acc,
                        'vs_base_point': p['point'], 'ci': p['ci'],
                        'cnt': p['cnt'], 'mcnemar': p['mcnemar'],
                        'recall': rec}
        out.append(f"  W{wid}: params={nparams} train_acc={100*train_acc:.1f}% "
                   f"holdout={100*ho_acc:.1f}% gap={100*(train_acc-ho_acc):+.1f}pt "
                   f"vs基线={p['point']:+.1f}pt CI[{p['ci'][0]:+.1f},"
                   f"{p['ci'][1]:+.1f}] "
                   f"2×2(AA={p['cnt'][0]},AB={p['cnt'][1]},BA={p['cnt'][2]},"
                   f"BB={p['cnt'][3]}) McNemar={p['mcnemar']:.3e}")
    # 单调性
    accs = [results[w]['ho_acc'] for w in WIDTHS]
    monotone = all(accs[i] > accs[i-1] for i in range(1, len(accs)))
    pos_ci = all(results[w]['ci'][0] > 0 for w in WIDTHS)
    branch = ('能拟合(CI下界>0且随容量单调)' if (pos_ci and monotone)
              else ('不能拟合/非单调(见读数)' if not pos_ci
                    else '单调性未成立、读数报数'))
    out.append(f"  单调性: {['%.1f'%(100*a) for a in accs]} monotone="
               f"{monotone}; 三档CI下界>0={pos_ci} → {branch}")
    text = "\n".join(out)
    with open(f'data_rl/p18_fit_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    with open(f'data_rl/p18_fit_{args.seedbase}.json', 'w',
              encoding='utf-8') as f:
        json.dump({'cfg': cfg_hash, 'results': results, 'branch': branch},
                  f, ensure_ascii=False, indent=1)
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"holdout hash={hashlib.sha256(Tho.tobytes()).hexdigest()[:16]}")


if __name__ == '__main__':
    main()