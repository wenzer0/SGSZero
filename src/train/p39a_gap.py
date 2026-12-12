# -*- coding: utf-8 -*-
"""P39 件A：编码缺口直测 + 消融核验（零成本、决定性）。

(1) 消融核验（执行令第 1 条数据自行复算）：8 特征 GBDT holdout R² vs
    去时间代理 vs 只时间代理 vs 只 pile。
(2) 编码缺口直测：BC451 真实决策点上按 hp<maxHp / hp==maxHp 两组：
    ① BC451 动作分布 TV 距离；② teacher(prior_decide) 两组「选桃」比例。
    判据：TV<0.05 且 teacher 选桃差>0.3 → 「学生看不见血量」坐实。
代码依据：p21_common.seq_encode 每槽=32牌型+8先验+1存在、无 hp/maxHp；
prior_decide 吃桃条件 p.hp < p.maxHp。
(3) 件D 口径：R² 局内/局间分解（实测局间 0.4618/局内 0.1384 引用）；
    值头指标= batch 内 A_eff std 降幅；holdout R² 退役。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p32_vd_awr import NetVD
from p38_upper import feats8, collect_G_pairs, cv_r2, GBDT
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def ablation():
    """8 特征 GBDT 消融：全/去时间代理(rnd,pile,late)/只时间/只pile。"""
    samples = collect_G_pairs(20261127, 400, rng_seed=2026)
    game_ids = sorted(set(s[0] for s in samples))
    rng = np.random.RandomState(11)
    rng.shuffle(game_ids)
    ho_ids = set(game_ids[:len(game_ids) // 5])
    tr_ids = set(game_ids) - ho_ids
    X = np.array([s[1] for s in samples])
    y = np.array([s[2] for s in samples])
    tr = np.array([i for i, s in enumerate(samples) if s[0] in tr_ids])
    ho = np.array([i for i, s in enumerate(samples) if s[0] in ho_ids])
    sets = {
        '全8': [0, 1, 2, 3, 4, 5, 6, 7],
        '去时间代理(rnd/pile/late)': [0, 1, 2, 5, 6],
        '只时间代理(rnd,pile,late)': [3, 4, 7],
        '只pile': [4],
    }
    out = {}
    for nm, cols in sets.items():
        m = GBDT(n_trees=150, depth=2, lr=0.1, rng_seed=7)
        m.fit(X[tr][:, cols], y[tr])
        pred = m.predict(X[ho][:, cols])
        yho = y[ho]
        ss_res = float(((pred - yho) ** 2).sum())
        ss_tot = float(((yho - yho.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        out[nm] = r2
        print(f"[p39 消融] {nm}: holdout R²={r2:.4f}", flush=True)
    return out


def tv_distance(p1, p2):
    """两概率分布的 total variation。"""
    return 0.5 * float(np.abs(np.asarray(p1) - np.asarray(p2)).sum())


def gap_test(seedbase, m=400):
    """BC451 决策点按 hp 分组：动作分布 TV + teacher 选桃比例。"""
    ck = f'data_rl/p21bc451_seed{"1" if seedbase==20261127 else "2"}.pt'
    _sd = torch.load(ck, map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd2 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd2['policy.weight'] = _sd['head.weight']
    sd2['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd2, strict=False)
    deck = C.build_full_deck()
    rng = random.Random(2026)
    act_low, act_full = [], []
    tao_low, tao_full = [], []
    n_low = n_full = 0
    for _ in range(m):
        sd = seedbase * 1000 + rng.randint(0, 9000)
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
        cards = act_choices(zhu)
        if not cards:
            continue
        s = seq_encode(g, zhu, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='policy')[0]
        n_card = len(cards)
        m0 = torch.full((12,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a_bc = int(torch.argmax(q[:12] + m0).item())
        pr = prior_decide(g, zhu)
        a_pr = pr[0] if pr is not None else 11
        name = None
        if a_pr < 11 and a_pr < len(cards):
            name = getattr(cards[a_pr], 'name', '?')
        is_tao = 1.0 if name == 'tao' else 0.0
        if zhu.hp < zhu.maxHp:
            n_low += 1
            act_low.append(a_bc)
            tao_low.append(is_tao)
        else:
            n_full += 1
            act_full.append(a_bc)
            tao_full.append(is_tao)
    # 动作分布（12 类）
    def dist(arr, n=12):
        d = np.zeros(n)
        for a in arr:
            if 0 <= a < n:
                d[a] += 1
        return d / max(1, len(arr))
    p_low = dist(act_low)
    p_full = dist(act_full)
    tv = tv_distance(p_low, p_full)
    t_low = float(np.mean(tao_low)) if tao_low else 0.0
    t_full = float(np.mean(tao_full)) if tao_full else 0.0
    print(f"[p39 gap s{'1' if seedbase==20261127 else '2'}] "
          f"hp<max n={n_low} hp==max n={n_full} "
          f"BC451 动作分布 TV={tv:.4f} "
          f"teacher 选桃 hp<={t_low:.3f} hp==={t_full:.3f} "
          f"差={t_low-t_full:+.3f}", flush=True)
    return {'TV': tv, 'tao_low': t_low, 'tao_full': t_full,
            'n_low': n_low, 'n_full': n_full}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH,
           'notes': '件A 编码缺口直测(TV+teacher选桃)/消融核验/件D口径'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p39a] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    rows = {}
    ab = ablation()
    rows['ablation'] = ab
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        rows[nm] = gap_test(sdb, m=400)
    r1 = rows['s1']
    tv_ok = r1['TV'] < 0.05
    tao_ok = (r1['tao_low'] - r1['tao_full']) > 0.3
    verdict = ('学生看不见血量坐实' if (tv_ok and tao_ok) else
               '未达判据（TV 或 teacher 选桃差一项未过）')
    print(f"[p39a 判据] TV<0.05={tv_ok} teacher选桃差>0.3={tao_ok} "
          f"→ {verdict}", flush=True)
    out = {'cfg': cfg_hash, 'rows': rows, 'verdict': verdict,
           'dimension_note': '件D: R²局间0.4618/局内0.1384引用; '
                             '值头指标=batch内A_eff std降幅; holdout R²退役'}
    with open('data_rl/p39_a.log', 'w', encoding='utf-8') as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == '__main__':
    main()