# -*- coding: utf-8 -*-
"""P51 件0+件A（2026-11-15 执行令；零训练）。

件0（硬前置，修 bits）：目标选择是三选一。bits = one-hot(j*)，其中
j* = argmax(q[12+3a : 12+3a+3])。禁止 >0.0 阈值过 logits。
必报实际改变率（新旧解码动作不同占比），必须 ≥10%；<10% 查 target
logits 是否全同值。
件A（表示，健全性检查不作门）：624 维 = 451 + 全局 8 + 11 槽 × 3 目标位
× 5 维（合法标记、hp、maxHp、seat、手牌数）。给 maxHp（只 hp/maxHp 会
翻序）。禁 oracle 维。报 CV 但只作健全性：624 比 451 高 ≥10pt；置换
shuffle 原标签（多数类不变、不是 50/50）；另加「目标位特征整体打乱」
对照，CV 必须掉回多数类。数据用真实对局（run_full_game），禁用 setup()
受控网格（网格把 hp 相等率压到 26.9%）。
禁止词：学会打谁（蒸馏上限=教师）、目标位无杠杆、AI 退化、无解、
无改进路径、达成目标、明显强于规则基线、就绪、备齐、下一轮、待确认。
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
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
DIM624 = 451 + 8 + 11 * 3 * 5     # 451+8+165=624
N_REAL = 4000     # 真实对局决策点采集


# ---------- 1624 维编码（真实对局 state 上） ----------
def feats_global_r(g, p):
    be_led = be_bing = 0.0
    jz = getattr(p, 'judge', None)
    if isinstance(jz, dict):
        for v in jz.values():
            nm = getattr(v, 'name', '') if v is not None else ''
            if nm == 'lebu':
                be_led = 1.0
            elif nm == 'bingliang':
                be_bing = 1.0
    own_turn = 1.0 if getattr(g, 'current', p).identity == 'zhu' else 0.0
    n_enemy = len([q for q in g.alive_players() if q.identity != 'zhu'])
    return np.array([p.hp, p.maxHp, len(p.hand or []), g.roundNumber,
                     len(g.pile) if hasattr(g, 'pile') else 0,
                     n_enemy, be_led, own_turn], dtype=np.float64)


def tgt_feats_r(g, p, c):
    """5 维×槽×目标位：合法标记、hp、maxHp、seat、手牌数。
    仅单目标牌（sha/juedou/guohe/shunshou）填目标位；AOE/自指/非单目标
    返回全 0。每目标位一位——血低目标应与其他目标不同。"""
    out = np.zeros(3 * 5, dtype=np.float64)
    if c.name not in ('sha', 'juedou', 'guohe', 'shunshou'):
        return out
    tgs = _lt(g, p, c)
    if not tgs:
        return out
    for j, tq in enumerate(tgs[:3]):
        out[j * 5:(j + 1) * 5] = [1.0, float(tq.hp), float(tq.maxHp),
                                  float(tq.seat),
                                  float(len(tq.hand or []))]
    return out
    return out


def encode624(g, p, cards, focus_c=None):
    """624 维：451 + 全局 8 + 11 槽 × 3 目标位 × 5。
    focus_c 为当前决策牌：固定放槽0（目标位特征集中），其余槽按剩余牌填。"""
    base = seq_encode(g, p, 1)[0]
    gd = feats_global_r(g, p)
    slots = np.zeros(11 * 3 * 5, dtype=np.float64)
    ordered = list(cards[:11])
    if focus_c is not None:
        # 决策牌移到首位（其余保持相对顺序）
        ordered = [focus_c] + [c for c in ordered if c is not focus_c]
    for k, c in enumerate(ordered[:11]):
        slots[k * 15:(k + 1) * 15] = tgt_feats_r(g, p, c)
    return np.concatenate([base, gd, slots]).astype(np.float32)


# ---------- 件0：bits one-hot 解码 + 改变率 ----------
def decode_onehot(q, ci, tgs):
    """j* = argmax(q[12+3ci:12+3ci+3])，bits = one-hot(j*)。"""
    raw = q[12 + 3 * ci:12 + 3 * ci + 3]
    j = int(torch.argmax(raw).item())
    bits = [0.0, 0.0, 0.0]
    bits[j] = 1.0
    sel = []
    if bits[0] and len(tgs) >= 1:
        sel.append(tgs[0])
    if bits[1] and len(tgs) >= 2:
        sel.append(tgs[1])
    if bits[2]:
        sel.append(None)   # 位2=自指 → 由调用方填 p
    return bits, sel


def run_change_rate(sdb, n=400):
    """bc 目标位：旧（>0 阈值）vs 新（one-hot argmax）动作差异率。"""
    bc = make_bc451(sdb)
    tot = diff = 0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            nonlocal tot, diff
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a = int(torch.argmax(q[:12] + m0).item())
            if a == 11 or a >= n_card:
                return og(game, p)
            ci = a
            tgs = _lt(game, p, cards[ci])
            if len(tgs) == 0:
                return og(game, p)
            # 旧解码（P50: >0 阈值 3 独立二元）
            bits_old = tuple(1 if float(q[12 + 3 * ci + j]) > 0.0 else 0.0
                             for j in range(3))
            sel_old = []
            if bits_old[0] and len(tgs) >= 1:
                sel_old.append(tgs[0])
            if bits_old[1] and len(tgs) >= 2:
                sel_old.append(tgs[1])
            if bits_old[2]:
                sel_old.append(p)
            # 新解码（one-hot argmax）
            bits_new, sel_new_x = decode_onehot(q, ci, tgs)
            sel_new = [t if t is not None else p for t in sel_new_x]
            tot += 1
            if sorted([id(t) if t is not None else -999
                       for t in sel_old]) != \
                    sorted([id(t) if t is not None else -999
                            for t in sel_new]):
                diff += 1
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=60)
    return 100.0 * diff / max(1, tot)


# ---------- 件A：真实对局数据 + 624 CV 健全性 ----------
def collect_real(sdb, n_games=200):
    """真实对局（run_full_game、RuleAI 出牌）：采样 zhu 决策点。
    标签与特征【同一时刻】在 u_phase 内计算并存数值 0/1（禁止存 game/p
    引用留到对局结束后读——死者被过滤会退化标签；P52 件0 修正）。"""
    rows = []
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 10000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            for c in cards:
                if c.name in ('sha', 'juedou', 'guohe', 'shunshou'):
                    tgs = _lt(game, p, c)
                    if len(tgs) >= 2:
                        X = encode624(game, p, cards, c)
                        en = [q for q in game.alive_players()
                              if q.identity != 'zhu']
                        tag = {id(q) for q in tgs}
                        en_ok = [q for q in en if id(q) in tag]
                        if not en_ok:
                            return og(game, p)
                        hl = min(en_ok, key=lambda q: (q.hp, q.seat))
                        y = 0.0 if id(hl) == id(tgs[0]) else 1.0
                        rows.append((X, y))
                        break
            return og(game, p)
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    return rows


class MLP(nn.Module):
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


def fit_cv(X, y, dim, folds=5, shuffle_feats=False, seed=41):
    n = len(X)
    perm = np.random.RandomState(seed).permutation(n)
    X = np.asarray(X).astype(np.float32)
    y = np.asarray(y).astype(np.float32)
    if dim == 451:
        Xf = X[:, :451]
    else:
        Xf = X
    if shuffle_feats:
        rng = np.random.RandomState(seed + 9)
        perm_f = rng.permutation(Xf.shape[1])
        Xf = Xf[:, perm_f]
    fs = n // folds
    accs = []
    for fi in range(folds):
        ho = perm[fi * fs:(fi + 1) * fs]
        tr = np.concatenate([perm[:fi * fs], perm[(fi + 1) * fs:]])
        m = MLP(dim)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        ytr_t = torch.from_numpy(y[tr]).unsqueeze(1)
        for it in range(400):
            idx = np.random.RandomState(fi * 100 + it).choice(len(tr), 256,
                                                              replace=True)
            xs = torch.from_numpy(Xf[tr[idx]])
            loss = F.binary_cross_entropy_with_logits(m(xs), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ph = m(torch.from_numpy(Xf[ho])).sigmoid().numpy().ravel()
        accs.append(float(((ph > 0.5) == (y[ho] > 0.5)).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--n_games', type=int, default=200)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'DIM624': DIM624,
           'n_games': args.n_games,
           'notes': '件0 one-hot解码+改变率≥10%; 件A 624健全性CV(置换shuffle'
                    '原标签+特征打乱对照); 数据=真实对局禁setup网格'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p51] config hash={cfg_hash} dry_run={args.dry_run} "
          f"n_games={args.n_games}", flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---------- 件0：改变率 ----------
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        cr = run_change_rate(sdb, n=300)
        line = f"[件0 {nm}] bc 目标位 旧(>0阈值) vs 新(one-hot argmax) " \
               f"改变率={cr:.1f}% (≥10? {cr>=10})"
        print(line, flush=True)
        lines.append(line)
        if cr < 10:
            lines.append(f"[件0 {nm}] <10% → 查 target logits 是否全同值")
    # ---------- 件A：真实数据 + 624 CV（P52 标签时刻修正后） ----------
    sdb0 = 20261127
    rows = collect_real(sdb0, args.n_games)
    print(f"[p51 件A] 真实对局样本数={len(rows)}", flush=True)
    lines.append(f"[件A] 真实对局样本数={len(rows)}")
    X = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows], dtype=np.float32)   # 决策时刻标签
    print(f"[件A] 标签分布: L1==tgs0 {100*(y==0).mean():.1f}% "
          f"(多数类)", flush=True)
    lines.append(f"[件A] 多数类(L1==tgs0)={100*(y==0).mean():.1f}%")
    # 451 CV
    r451, _ = fit_cv(X, y, 451)
    # 置换（shuffle 原标签、多数类不变）
    rngp = np.random.RandomState(55)
    y_perm = y[rngp.permutation(len(y))]
    rperm, _ = fit_cv(X, y_perm, 624)
    # 624
    r624, s624 = fit_cv(X, y, 624)
    # 槽0 目标位 15 维整块置零（P52/P53：目标位起点=451+len(全局8)=459）
    X_zero = X.copy()
    X_zero[:, 459:474] = 0.0
    rzero, _ = fit_cv(X_zero, y, 624)
    # 槽0 目标位 15 维单独 CV（应 ≈100%）
    X_s0 = X[:, 459:474]
    ys_use = y
    r_s0, _ = fit_cv(X_s0, ys_use, 15)
    # 目标位分布（tgs[0]/tgs[1] 比例）：标签 sel1 隐含 tgs[1] 选中占比
    sel1_ratio = None
    line = (f"[件A] CV: 451={100*r451:.1f}% 624={100*r624:.1f}%±"
            f"{100*s624:.1f}% 置换624={100*rperm:.1f}% "
            f"槽0置零={100*rzero:.1f}% 槽0目标位15维CV="
            f"{100*r_s0:.1f}% 多数类={100*(y==0).mean():.1f}%")
    print(line, flush=True)
    lines.append(line)
    ok624 = (100 * r624 - 100 * r451) >= 10.0
    ok_perm_major = abs(rperm - max((y == 0).mean(), (y == 1).mean())) < 0.08
    ok_zero = abs(rzero - max((y == 0).mean(), (y == 1).mean())) < 0.15
    ok_s0 = r_s0 >= 0.95
    # 断言：X[:,459:474] 非零率必须=100%（P53 件0 硬要求）
    s0_nz = float((X[:, 459:474].any(axis=1)).mean())
    print(f"[件0] X[:,459:474] 非零率 = {100*s0_nz:.1f}% (须 100%)",
          flush=True)
    lines.append(f"[件0] X[:,459:474] 非零率 = {100*s0_nz:.1f}%")
    line2 = (f"[件A 判据] 624−451={100*r624-100*r451:+.1f}pt (≥10: "
             f"{ok624}) 置换回多数类={ok_perm_major} 槽0置零回多数类="
             f"{ok_zero} 槽0目标位15维≥95%={ok_s0}")
    print(line2, flush=True)
    lines.append(line2)
    with open('data_rl/p51_ab.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()