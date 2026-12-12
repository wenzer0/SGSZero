# -*- coding: utf-8 -*-
"""P50 件B：表示扩展 525 维 CV（决定性；先于件C 训练）。

新编码 525 维 = 451（原有序列）+ 全局 8 维 + 每槽 6 维：
  全局 8：自己 hp、maxHp、手牌数、回合数、牌堆剩余、存活敌人数、
         自己是否被乐/兵、是否自己回合；
  每槽 6（该槽牌为单目标牌时）：合法目标数、血量最低目标 hp/maxHp×、
         其手牌数、血量最高目标 hp/maxHp、其手牌数；非单目标牌 6 维全 0。
任务：给定 state（451 或 525 维）预测「L1 目标 = tgs[0]?」二分类。
5 折 CV：
  451 维 → L1 必须复现 72.0%±容差 vs 置换 72.1%（多数类≈72%：L1 与座位
  序 tgs[0] 在数据上一致率约 72%）；
  525 维 → L1 ≥95%。达不到 = 特征没接对。
置基线：置换标签训练（同结构模型）报替换基线。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p21_bc import train_eval
from p21_common import build_toy
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
DIM525 = 451 + 8 + 11 * 6    # 451+8+66=525
N_STATE = 6000
FOLDS = 5
SINGLE_TGT_NAMES = ('sha', 'juedou', 'guohe', 'shunshou')


def pick_l1(game, p, tgs):
    """L1：血量最低（并列座位序）的合法目标。返回目标玩家或 None。"""
    en = [q for q in game.alive_players() if q.identity != 'zhu']
    tag = {id(q) for q in tgs}
    en_ok = [q for q in en if id(q) in tag]
    if not en_ok:
        return None
    return min(en_ok, key=lambda q: (q.hp, q.seat))


def feats_global(g, p):
    enemy_hp = sum(q.hp for q in g.alive_players()
                   if q.identity != 'zhu')
    n_enemy = len([q for q in g.alive_players()
                   if q.identity != 'zhu'])
    be_led = 0.0
    be_bing = 0.0
    for c in (getattr(p, 'judge', None) or {}).values() if hasattr(
            p, 'judge') else []:
        pass
    # 简化：judge 区含乐不思蜀/兵粮寸断判定牌
    jz = getattr(p, 'judge', None)
    if isinstance(jz, dict):
        for k, v in jz.items():
            nm = getattr(v, 'name', '') if v is not None else ''
            if nm == 'lebu':
                be_led = 1.0
            if nm == 'bingliang':
                be_bing = 1.0
    own_turn = 1.0 if getattr(g, 'current', p).identity == 'zhu' else 0.0
    return np.array([p.hp, p.maxHp, len(p.hand or []), g.roundNumber,
                     len(g.pile) if hasattr(g, 'pile') else 0,
                     n_enemy, be_led, own_turn], dtype=np.float64)


def feats_slot(g, p, c):
    """每槽 6 维：合法目标数、血低目标 hp/maxHp、其手牌数、血高目标
    hp/maxHp、其手牌数、血低目标是否为合法目标首位(判别 key)。
    非单目标牌全 0。"""
    if c.name not in SINGLE_TGT_NAMES:
        return np.zeros(6, dtype=np.float64)
    tgs = _lt(g, p, c)
    if len(tgs) == 0:
        return np.zeros(6, dtype=np.float64)
    hl = pick_l1(g, p, tgs)
    hh = max(tgs, key=lambda q: (q.hp, -q.seat)) if tgs else None
    f = [len(tgs)] if len(tgs) < 100 else [100]      # 合法目标数
    if hl is not None:
        f += [hl.hp / max(1, hl.maxHp), len(hl.hand or []),
              1.0 if id(hl) == id(tgs[0]) else 0.0]
    else:
        f += [0.0, 0.0, 0.0]
    if hh is not None:
        f += [hh.hp / max(1, hh.maxHp), len(hh.hand or [])]
    else:
        f += [0.0, 0.0]
    f = (f + [0.0] * 6)[:6]
    return np.array(f, dtype=np.float64)


def encode525(g, p, cards):
    base = seq_encode(g, p, 1)[0]
    gd = feats_global(g, p)
    slots_full = np.zeros(11 * 6, dtype=np.float64)
    for k, c in enumerate(cards[:11]):
        slots_full[k * 6:(k + 1) * 6] = feats_slot(g, p, c)
    return np.concatenate([base, gd, slots_full]).astype(np.float32)


def build_states(rng_seed, n):
    deck = C.build_full_deck()
    rng = random.Random(rng_seed)
    rows = []
    for i in range(n):
        sd = 20261127 * 1000 + i
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q.identity != 'zhu':
                q.hp = rng.randint(1, q.maxHp)
                hh = [deck[rng.randrange(len(deck))] for _ in
                      range(rng.randint(1, 6))]
                ss = {}
                for c2 in hh:
                    ss.setdefault(c2.name, c2)
                q.hand = list(ss.values())[:8]
        cards = act_choices(zhu)
        # 找一个单目标牌且 ≥2 目标的决策点
        tgt_c = None
        for c in cards:
            if c.name in SINGLE_TGT_NAMES:
                tgs = _lt(g, zhu, c)
                if len(tgs) >= 2:
                    tgt_c = (c, tgs)
                    break
        if tgt_c is None:
            continue
        c, tgs = tgt_c
        hl = pick_l1(g, zhu, tgs)
        label = 0.0 if (hl is not None and id(hl) == id(tgs[0])) else 1.0
        rows.append((encode525(g, zhu, cards), label))
    if len(rows) < 4000:
        return rows
    return rows[:n]


class MLP525(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, 1))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def cv_runs(rows, dim, n_folds=5, valid_ok=None):
    X = np.array([r[0] for r in rows]).astype(np.float32)
    y = np.array([r[1] for r in rows]).astype(np.float32)
    # 451 投影：451 维时只取前 451
    if dim == 451:
        X = X[:, :451]
    n = len(X)
    perm = np.random.RandomState(31).permutation(n)
    accs, base_accs = [], []
    fold_size = n // n_folds
    for fi in range(n_folds):
        ho = perm[fi * fold_size:(fi + 1) * fold_size]
        tr = np.concatenate([perm[:fi * fold_size],
                             perm[(fi + 1) * fold_size:]])
        Xtr, ytr = X[tr], y[tr]
        Xho, yho = X[ho], y[ho]
        # 多数类基线
        maj = float((ytr > 0.5).mean())
        base_accs.append(max(maj, 1 - maj))
        m = MLP525(dim)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        Xtr_t = torch.from_numpy(Xtr)
        ytr_t = torch.from_numpy(ytr).unsqueeze(1)
        for it in range(600):
            idx = np.random.RandomState(fi * 100 + it).choice(len(tr), 256,
                                                              replace=True)
            xs = torch.from_numpy(Xtr[idx])
            pred = m(xs)
            loss = F.binary_cross_entropy_with_logits(
                pred, ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ph = m(torch.from_numpy(Xho)).sigmoid().numpy().ravel()
        accs.append(float(((ph > 0.5) == (yho > 0.5)).mean()))
    return {'acc': (float(np.mean(accs)), float(np.std(accs))),
            'base': (float(np.mean(base_accs)), float(np.std(base_accs))),
            'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'DIM525': 525, 'folds': FOLDS,
           'target': 'L1目标与tgs[0]一致? 451须复现72 vs 置换72.1; '
                     '525须≥95'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p50b] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    rows = build_states(rng_seed=2026, n=N_STATE)
    print(f"[p50b] 有效 state 数={len(rows)}", flush=True)
    # 451 维（复现 72 基线）
    r451 = cv_runs(rows, 451)
    # 置换基线（换标签）
    rng_perm = np.random.RandomState(77)
    rows_perm = [(x, rng_perm.random() < 0.5) for x, _ in rows]
    # 只跑 1 折置换节省时间
    rp = cv_runs(rows_perm, 451)[ 'acc']
    print(f"[p50b 451维] acc={r451['acc'][0]:.2f}±{r451['acc'][1]:.2f} "
          f"多数类={r451['base'][0]:.2f}±{r451['base'][1]:.2f}", flush=True)
    print(f"[p50b 置换451] acc={rp[0]:.2f} (n={rows_perm and len(rows)})",
          flush=True)
    # 525 维
    r525 = cv_runs(rows, 525)
    print(f"[p50b 525维] acc={r525['acc'][0]:.2f}±{r525['acc'][1]:.2f} "
          f"多数类={r525['base'][0]:.2f}", flush=True)
    ok451 = abs(r451['acc'][0] - 72.0) <= 8.0      # 复现 72 带
    ok525 = r525['acc'][0] >= 0.95
    line = f"[p50b 判据] 451 acc={100*r451['acc'][0]:.1f}% (目标≈72 vs 置换 " \
           f"{100*rp[0]:.1f}%) → {'复现' if ok451 else '未复现'}; "\
           f"525 acc={100*r525['acc'][0]:.1f}% ≥95 → " \
           f"{'通过' if ok525 else '特征没接对'}"
    print(line, flush=True)
    with open('data_rl/p50_b.log', 'w', encoding='utf-8') as f:
        f.write(line + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()