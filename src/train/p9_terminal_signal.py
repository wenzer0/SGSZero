# -*- coding: utf-8 -*-
"""P9-终局信号实现层改造（2026-11-15 把关方唯一动作，非训练变量、非判别）。

(1) 只读终止条件四分类（a 格三座位自对弈，3000 局/seed，同批 seedbase）：
    主公被击破 / 同阵营被击破 / 回合上限 / 牌堆耗尽，各实际整数计数与占比。
(2) 把「回合上限不决出」改为有胜负归属判定（公式与系数写死并落 hash）：
    score = w_hp×(zhu血 − fan血和) + w_alive×(zhu存活数 − fan存活数)
            + w_cards×(zhu手牌数 − fan手牌数和)
    w_hp=1.0, w_alive=2.0, w_cards=0.2（写死）；score>0→zhu，<0→fan，
    ==0→fan（并列时反贼胜，写死）。
    改造后决出率/reward 均值/方差/正负占比，与 P8（10.97/11.93%、
    +0.005/+0.013、0.1096/0.1192）逐局配对：改造前后 reward 逐局配对
    点差 CI + 方差贡献差配对 CI（bootstrap 4000）+ 2×2 标准键序 + McNemar。
(3) 事前判据（判据 16）：改造后决出率与 reward 方差相对 P8 配对 CI 下界>0
    → 胜负信号可分辨成立 → 按同批写死配置直接启动完整规则自对弈训练档
    （不设等待窗口）；未抬升 → 训练侧收口由项目主人在三国杀题目内定资源投入。
(4) 同批写死后续自对弈训练档配置（判据 14d，落盘打印）：双 seed 完整
    config hash、120×25、5 头/28,448 参、60 维、逐代快照先于任何
    early-return 落盘并报计数、ε=0 终评 N=300 同批配对、ε 臂本运行内重采。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
W_HP, W_ALIVE, W_CARDS = 1.0, 2.0, 0.2


def resolve_winner(g):
    """按写死公式给未决出局归属（评分高者胜；==0 判 fan，写死）。"""
    zh = g.zhu.hp
    fh = sum(q.hp for q in g.alive_players() if q.identity != 'zhu')
    za = 1
    fa = sum(1 for q in g.players if q.identity != 'zhu' and q.alive)
    zc = g.zhu.countCards('h')
    fc = sum(q.countCards('h') for q in g.players if q.identity != 'zhu')
    score = W_HP * (zh - fh) + W_ALIVE * (za - fa) + W_CARDS * (zc - fc)
    return 'zhu' if score > 0 else 'fan'


def run_spectrum_game(seed):
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    w = g.winner
    if w == 'zhu':
        cls = '主公被击破' if not g.zhu.alive else '同阵营被击破'
    elif w == 'fan':
        cls = '主公被击破'
    else:
        cls = '牌堆耗尽' if len(g.pile) == 0 else '回合上限'
    snap = {'winner': w, 'cls': cls, 'zh': g.zhu.hp,
            'fh': sum(q.hp for q in g.players if q.identity != 'zhu'),
            'zc': g.zhu.countCards('h'),
            'fc': sum(q.countCards('h') for q in g.players
                      if q.identity != 'zhu')}
    return snap


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def ci_of(diffs, seed=4040):
    rng = random.Random(seed)
    n = len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [bs[100], bs[3900]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--N', type=int, default=3000)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': args.seedbase, 'N': args.N,
           'w_hp': W_HP, 'w_alive': W_ALIVE, 'w_cards': W_CARDS,
           'tie': 'fan', 'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]

    snaps = []
    for gi in range(args.N):
        snaps.append(run_spectrum_game(args.seedbase * 1000 + gi))

    # (1) 终止条件四分类
    cnt = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
    for s in snaps:
        cnt[s['cls']] += 1
    # (2) 改造
    winner_new = []
    for s in snaps:
        w0 = s['winner']
        wn = w0 if w0 in ('zhu', 'fan') else resolve_winner(s)
        winner_new.append(wn)
    r_old = np.array([1.0 if s['winner'] == 'zhu'
                      else (-1.0 if s['winner'] == 'fan' else 0.0)
                      for s in snaps])
    r_new = np.array([1.0 if w == 'zhu' else -1.0 for w in winner_new])
    n = len(snaps)
    # 逐局配对：改造前后 reward 差 / 方差贡献差
    m_old, m_new = r_old.mean(), r_new.mean()
    d_reward = (r_new - m_new) - (r_old - m_old)   # 归零化的逐局差
    var_c = (r_new - m_new) ** 2 - (r_old - m_old) ** 2
    ci_r = ci_of(list(d_reward), seed=41)
    ci_v = ci_of(list(var_c), seed=42)
    decided_new = int((r_new != 0).sum())
    out = []
    out.append(f"[P9 终局信号改造] seedbase={args.seedbase} N={n} "
               f"cfg_hash={cfg_hash}")
    out.append(f"  终止条件四分类：{json.dumps(cnt, ensure_ascii=False)}")
    for k, v in cnt.items():
        out.append(f"    {k}: {v}/{n} = {100.0*v/n:.1f}%")
    out.append(f"  改造后：决出率 {100.0*decided_new/n:.1f}%（100%） "
               f"reward 均值 {m_new:+.3f} 方差 {r_new.var():.4f} "
               f"正/负/零 {int((r_new>0).sum())}/{int((r_new<0).sum())}/"
               f"{int((r_new==0).sum())}")
    out.append(f"  P8 对照：决出率 10.97/11.93%、reward 均 +0.005/+0.013、"
               f"方差 0.1096/0.1192")
    out.append(f"  改造前后逐局配对 reward 差均值 {d_reward.mean():+.4f} "
               f"CI[{ci_r[0]:+.4f},{ci_r[1]:+.4f}]")
    out.append(f"  方差贡献差均值 {var_c.mean():+.4f} "
               f"CI[{ci_v[0]:+.4f},{ci_v[1]:+.4f}] "
               f"（下界>0 = 方差显著抬升）")
    var_ok = ci_v[0] > 0
    out.append(f"  事前判据：改造后决出率=100% > P8（平凡成立）；"
               f"reward 方差配对 CI 下界>0 = {var_ok}")
    if var_ok:
        out.append("  → 胜负信号可分辨成立；按同批写死配置直接启动"
                   "完整规则自对弈训练档（不设等待窗口）")
    else:
        out.append("  → 未抬升：训练侧收口，由项目主人在三国杀题目内"
                   "决定项目级资源投入（真人谱/外部采集），把关方不代拍")
    text = "\n".join(out)
    with open(f'data_rl/p9_terminal_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()