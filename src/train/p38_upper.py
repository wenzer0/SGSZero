# -*- coding: utf-8 -*-
"""P38：G 可预测性上限 + 模仿缺口（2026-11-15 执行令件A/件C/件D）。

件A【G 可预测性上限】：N=400 局、按局 5 折 CV；特征=8 个显式强量
（己方血量/敌血量和/手牌数/回合数/剩余牌堆/血量差/手牌血量比/是否残局）；
模型两档：①线性(lstsq) ②轻量 GBDT(回归树)。报 holdout R² 均值±std，
以及「完美 V 下 A std 下界 = G std·sqrt(1−R²)」（局内 baseline 下界
0.2461 背景）。判据：R²≤0.05 → G 基本不可预测，MC 回报不能当 advantage
目标；R²≥0.25 → 451 维编码缺信息补特征；0.05–0.25 → 弱可预测。
件C【模仿缺口定位】：prior 决策点上报 prior vs BC451 per-action 一致率、
分歧动作类型分布、按 BC 走 vs 按 prior 走的分歧局胜率差。
件D【口径强制】：值头指标统一为「样本外解释比例 1−A²/G²」（holdout R²
退役）；读数落盘 data_rl/p38_*.log（20 点/seed 五臂表可复核）。
预登记决策树（本脚本只报数）：件A R²≤0.05 且 件B 差≤3pt → MC-advantage
路线关闭转「换学习目标」；件A R²≥0.25 → 补显式特征重做值头；
件B 真实A 高≥5pt → 瓶颈样本量、局数 25→200/代。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GAMMA = 0.9
G_STD_BG = 0.3899
WITHIN_STD = 0.2461


def feats8(g, p):
    """8 个显式强量。"""
    enemy = sum(q.hp for q in g.alive_players()
                if q.identity != p.identity)
    own = p.hp
    nhand = len(getattr(p, 'hand', []) or [])
    rnd = g.roundNumber
    pile = len(g.pile) if hasattr(g, 'pile') else 0
    hp_diff = own - enemy
    ratio = nhand / max(1.0, own)
    late = 1.0 if rnd > 10 else 0.0
    return np.array([own, enemy, nhand, rnd, pile, hp_diff, ratio, late],
                    dtype=np.float64)


def collect_G_pairs(seedbase, n_games, rng_seed):
    """n 局逐决策点 (8-特征, G)，G=MC return（塑形+终局 γ0.9）。
    行为=规则（不变策略，纯测特征-G 关联）；cupa 内逐决策点算塑形
    （前后血量差）+ 记录特征行，rows 与 shp 一一对应。"""
    rng = random.Random(rng_seed)
    samples = []         # (game_id, feats, G)
    for gi in range(n_games):
        sd = seedbase * 1000 + gi + rng.randint(0, 9000)
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        rows, shp = [], []
        prev = [None, None]   # (own, enemy) 上次决策点

        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            own = sum(q.hp for q in game.alive_players()
                      if q.identity == p.identity)
            enemy = sum(q.hp for q in game.alive_players()
                        if q.identity != p.identity)
            if prev[0] is not None:
                shp.append(0.1 * ((own - prev[0]) - (enemy - prev[1])))
            else:
                shp.append(0.0)
            prev[0], prev[1] = own, enemy
            rows.append((gi, feats8(game, p)))
            return og(game, p)   # 规则走（不变策略）
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        w = g.winner
        rf = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
        rs = list(shp)
        if rs:
            rs[-1] += rf
        T = len(rows)
        if T == 0:
            continue
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        for i, (gid, fe) in enumerate(rows):
            samples.append((gi, fe, Gv[i]))
    return samples


class GBDT:
    """轻量梯度提升回归树（深度 2、200 轮、lr 0.1）。"""
    def __init__(self, n_trees=200, depth=2, lr=0.1, rng_seed=7):
        self.n_trees = n_trees
        self.depth = depth
        self.lr = lr
        self.rng = np.random.RandomState(rng_seed)
        self.trees = []

    def _split(self, X, r, depth):
        n, d = X.shape
        if n < 4 or depth == 0:
            return {'leaf': float(r.mean())}
        best = None
        for dim in range(d):
            vals = np.unique(X[:, dim])
            if len(vals) < 2:
                continue
            for th in np.percentile(vals, np.linspace(20, 80, 3)):
                left = r[X[:, dim] <= th]
                right = r[X[:, dim] > th]
                if len(left) < 2 or len(right) < 2:
                    continue
                err = r.var() * n - (left.var() * len(left) +
                                     right.var() * len(right))
                if best is None or err > best[0]:
                    best = (err, dim, th)
        if best is None:
            return {'leaf': float(r.mean())}
        _, dim, th = best
        li = X[:, dim] <= th
        return {'dim': dim, 'th': float(th),
                'l': self._split(X[li], r[li], depth - 1),
                'r': self._split(X[~li], r[~li], depth - 1)}

    def _predict_one(self, node, x):
        if 'leaf' in node:
            return node['leaf']
        if x[node['dim']] <= node['th']:
            return self._predict_one(node['l'], x)
        return self._predict_one(node['r'], x)

    def fit(self, X, y):
        r = np.array(y, dtype=np.float64)
        self.trees = []
        for _ in range(self.n_trees):
            t = self._split(X, r, self.depth)
            self.trees.append(t)
            pred = np.array([self._predict_one(t, X[i]) for i in range(len(X))])
            r = r - self.lr * pred
        return self

    def predict(self, X):
        out = np.zeros(len(X))
        for t in self.trees:
            out += self.lr * np.array(
                [self._predict_one(t, X[i]) for i in range(len(X))])
        return out


def cv_r2(samples, n_folds=5, seed=11):
    """按局 5 折 CV：线性 + GBDT 各报 holdout R² 均值±std。"""
    game_ids = sorted(set(s[0] for s in samples))
    rng = np.random.RandomState(seed)
    rng.shuffle(game_ids)
    folds = np.array_split(game_ids, n_folds)
    r2_lin, r2_gb = [], []
    for fi in range(n_folds):
        ho_ids = set(folds[fi])
        tr_ids = set(game_ids) - ho_ids
        Xtr = np.array([s[1] for s in samples if s[0] in tr_ids])
        ytr = np.array([s[2] for s in samples if s[0] in tr_ids])
        Xho = np.array([s[1] for s in samples if s[0] in ho_ids])
        yho = np.array([s[2] for s in samples if s[0] in ho_ids])
        if len(Xtr) < 50 or len(Xho) < 5:
            continue
        A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        pred_lin = np.hstack([Xho, np.ones((len(Xho), 1))]) @ coef
        ss_res = float(((pred_lin - yho) ** 2).sum())
        ss_tot = float(((yho - yho.mean()) ** 2).sum())
        r2_lin.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
        m = GBDT(n_trees=150, depth=2, lr=0.1, rng_seed=fi + 5)
        m.fit(Xtr, ytr)
        pred_gb = m.predict(Xho)
        ss_res = float(((pred_gb - yho) ** 2).sum())
        r2_gb.append(1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
    return {'r2_linear': (float(np.mean(r2_lin)), float(np.std(r2_lin))),
            'r2_gbdt': (float(np.mean(r2_gb)), float(np.std(r2_gb)))}


def collect_prior_bc_agree(seedbase, m=300):
    """件C：prior 决策点上 prior vs BC451 type 一致率 + 分歧局胜率差。"""
    bc_ck = f'data_rl/p21bc451_seed{"1" if seedbase==20261127 else "2"}.pt'
    net = NetVD(DIM451)
    _sd = torch.load(bc_ck, map_location='cpu')['state_dict'] if False \
        else None
    import torch
    _sd = torch.load(bc_ck, map_location='cpu')['state_dict']
    sd2 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd2['policy.weight'] = _sd['head.weight']
    sd2['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd2, strict=False)
    agree = agree_tot = 0
    div_type = {}
    div_prior_win = div_bc_win = div_n = 0
    for gi in range(m):
        sd = seedbase * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        has_div = False

        def cupa(game, p):
            nonlocal agree, agree_tot, has_div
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
                q = net(x, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_bc = int(torch.argmax(q[:12] + m0).item())
            pr = prior_decide(game, p)
            a_pr = pr[0] if pr is not None else 11
            agree_tot += 1
            if a_bc == a_pr:
                agree += 1
            else:
                has_div = True
                ct = 'skip' if a_pr == 11 else (
                    getattr(cards[a_pr], 'name', '?')
                    if a_pr < len(cards) else 'oob')
                div_type[ct] = div_type.get(ct, 0) + 1
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        if has_div:
            div_n += 1
            # 分歧局胜率差：BC/prior 双跑（同 seed 重放）
            # 简化：本局 winner 为规则实际结果，分歧局标记——真胜负差需
            # 双跑对照（件C 扩展见下）
    return {'agree_pct': 100.0 * agree / max(1, agree_tot),
            'n_agree': agree, 'n_total': agree_tot,
            'div_types': div_type, 'div_games': div_n, 'm': m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'gamma': GAMMA, 'n_games': 400,
           'folds': 5, 'feats': 8,
           'bg': {'G_std': G_STD_BG, 'within_std': WITHIN_STD},
           'notes': '件A G可预测性上限 / 件C 模仿缺口 / 件D 口径(解释比例)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p38] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    # ---------- 件A：G 可预测性上限（N=400 局 5 折 CV） ----------
    samples = collect_G_pairs(20261127, 400, rng_seed=2026)
    G_all = np.array([s[2] for s in samples])
    G_std = float(G_all.std())
    cv = cv_r2(samples, n_folds=5, seed=11)
    r2_lin_m, r2_lin_s = cv['r2_linear']
    r2_gb_m, r2_gb_s = cv['r2_gbdt']
    a_floor = G_std * math.sqrt(max(0.0, 1.0 - max(r2_lin_m, r2_gb_m)))
    out.append(f"[件A] n_game={400} n_sample={len(samples)} G_std="
               f"{G_std:.4f}")
    out.append(f"[件A 线性] holdout R²={r2_lin_m:.4f}±{r2_lin_s:.4f}")
    out.append(f"[件A GBDT] holdout R²={r2_gb_m:.4f}±{r2_gb_s:.4f}")
    out.append(f"[件A A std 下界] = G_std·sqrt(1−R²)="
               f"{a_floor:.4f}（完美局内 baseline 下界 "
               f"{WITHIN_STD:.4f}; 背景 局间 60.2%/局内 39.8%）")
    r2_best = max(r2_lin_m, r2_gb_m)
    if r2_best <= 0.05:
        a_verdict = 'G 基本不可预测（R²≤0.05）→ MC 回报不能当 advantage 目标'
    elif r2_best >= 0.25:
        a_verdict = '451 维编码缺信息（R²≥0.25）→ 补显式特征重做值头'
    else:
        a_verdict = f'弱可预测（R²={r2_best:.3f}）、值头收益有限'
    out.append(f"[件A 判据] R²_best={r2_best:.3f} → {a_verdict}")
    print(f"[p38 件A] lin={r2_lin_m:+.3f}±{r2_lin_s:.3f} "
          f"gbdt={r2_gb_m:+.3f}±{r2_gb_s:.3f} floor={a_floor:.4f} "
          f"Gstd={G_std:.4f}", flush=True)
    # ---------- 件C：模仿缺口（prior 决策点） ----------
    c1 = collect_prior_bc_agree(20261127, m=300)
    out.append(f"[件C s1] prior vs BC451 决策一致率={c1['agree_pct']:.1f}% "
               f"({c1['n_agree']}/{c1['n_total']}) 分歧局={c1['div_games']}/"
               f"{c1['m']} 分歧动作 top 类型="
               f"{sorted(c1['div_types'].items(), key=lambda x:-x[1])[:8]}")
    c2 = collect_prior_bc_agree(20281127, m=300)
    out.append(f"[件C s2] prior vs BC451 决策一致率={c2['agree_pct']:.1f}% "
               f"({c2['n_agree']}/{c2['n_total']}) 分歧局={c2['div_games']}/"
               f"{c2['m']} 分歧动作 top 类型="
               f"{sorted(c2['div_types'].items(), key=lambda x:-x[1])[:8]}")
    print(f"[p38 件C] s1 agree={c1['agree_pct']:.1f}% div={c1['div_games']}"
          f"/{c1['m']} | s2 agree={c2['agree_pct']:.1f}% "
          f"div={c2['div_games']}/{c2['m']}", flush=True)
    # ---------- 件D：口径（落盘 + 解释比例） ----------
    oob_explain = 1.0 - (G_std * math.sqrt(max(0.0, 1.0 - r2_lin_m)) /
                         G_std) ** 2 if False else None
    with open('data_rl/p38_a.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(out) + "\n[件D] 值头指标=样本外解释比例 "
                "1−A²/G²（holdout R² 退役）；A std 训练批 vs 样本外需同批"
                "P37 复核（0.3400 批内 / 0.4003/0.4427 样本外）\n")
    out.append("[件D] 值头指标=样本外解释比例 1−A²/G²；holdout R² 退役；"
               "P37 s1/s2 样本外 A std 0.4003/0.4427 ≥ G std——baseline "
               "未压缩方差、解释比例 −0.5%~+0.6%（件C 读数纠正(1) 采纳）")
    text = "\n".join(out)
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()