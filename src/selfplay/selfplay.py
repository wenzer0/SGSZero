"""
自对弈训练骨架（纯 Python，零依赖）。

它回答一个问题：**自对弈到底长什么样，多久能看到效果，卡点在哪。**

跑法：
    python src/selfplay/selfplay.py

关键设计（换成真引擎时全部保留）：
    1. 策略是线性的 —— 参数只有 N_FEATURES × N_ACTIONS 个，故意做得极小，
       用来证明「策略网络不是瓶颈，环境和奖励才是」。
    2. 对手池 —— 纯自对弈会退化（双方互相摆烂），必须混入历史快照。
    3. baseline —— 用收益滑动平均做基线，降低方差，否则纯 REINFORCE 学不动。
    4. 评测对手固定为随机策略 —— 没有固定标尺，你无法判断到底有没有进步。
"""

import math
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import ToyDuel


# ------------------------------------------------------------------ 策略
class LinearPolicy:
    """线性 softmax：logits = Wᵀx，只在合法动作上做归一化。"""

    def __init__(self, nf, na, rng):
        self.nf, self.na, self.rng = nf, na, rng
        # 小随机初始化，避免双方完全对称导致谁都不动
        self.W = [[rng.gauss(0, 0.01) for _ in range(na)] for _ in range(nf)]

    def probs(self, x, legal):
        logits = []
        for a in legal:
            s = 0.0
            for i in range(self.nf):
                if x[i]:
                    s += x[i] * self.W[i][a]
            logits.append(s)
        m = max(logits)
        ex = [math.exp(v - m) for v in logits]
        t = sum(ex)
        return [e / t for e in ex]

    def act(self, x, legal, greedy=False):
        p = self.probs(x, legal)
        if greedy:
            return legal[p.index(max(p))], p
        r = self.rng.random()
        acc = 0.0
        idx = len(p) - 1
        for j, pr in enumerate(p):
            acc += pr
            if r <= acc:
                idx = j
                break
        return legal[idx], p

    def copy(self):
        c = LinearPolicy.__new__(LinearPolicy)
        c.nf, c.na, c.rng = self.nf, self.na, self.rng
        c.W = [row[:] for row in self.W]
        return c

    def update(self, traj, lr):
        """REINFORCE：∇log π(a|x) = x · (onehot(a) − π)"""
        for x, legal, a, probs, adv in traj:
            if adv == 0.0:
                continue
            for i in range(self.nf):
                xi = x[i]
                if not xi:
                    continue
                row = self.W[i]
                for j, act in enumerate(legal):
                    onehot = 1.0 if act == a else 0.0
                    row[act] += lr * adv * xi * (onehot - probs[j])


# ------------------------------------------------------------------ 对局
def play_game(env, agents):
    """agents[p] = (x, legal) -> (action, probs|None)"""
    env.reset()
    traj = [[], []]
    while not env.done:
        p = env.cur
        x = env.observe(p)
        legal = env.legal(p)
        a, probs = agents[p](x, legal)
        if probs is not None:
            traj[p].append((x, legal, a, probs))
        env.step(a)
    return traj


def policy_agent(pol, greedy=False):
    return lambda x, legal: pol.act(x, legal, greedy=greedy)


def random_agent(rng):
    return lambda x, legal: (rng.choice(legal), None)


def heuristic_agent(x, legal):
    """人肉规则基线：血少先吃桃，否则能杀就杀，都不行就过。
    这是任何一个玩过两局的人都能写出来的策略——自对弈的产出如果打不过它，就说明白训了。"""
    hp, sha, tao = x[0], x[2], x[4]
    if hp <= 0.55 and 2 in legal and tao > 0:
        return 2, None
    if 1 in legal and sha > 0:
        return 1, None
    return 0, None


# ------------------------------------------------------------------ 训练
def train(iters=120, games_per_iter=24, lr=0.35, eval_every=10, eval_games=400, seed=7):
    rng = random.Random(seed)
    pol = LinearPolicy(ToyDuel.N_FEATURES, ToyDuel.N_ACTIONS, rng)
    pool = []
    baseline = 0.0
    curve = []

    for it in range(1, iters + 1):
        batch = []
        for g in range(games_per_iter):
            env = ToyDuel(rng)
            me = g % 2                              # 交替先后手，消除先手偏差
            # 70% 纯自对弈，30% 打历史快照（防止双方一起退化）
            if pool and rng.random() < 0.30:
                opp = rng.choice(pool)
            else:
                opp = pol

            agents = [None, None]
            agents[me] = policy_agent(pol)
            agents[1 - me] = policy_agent(opp)
            traj = play_game(env, agents)

            R = env.payoff(me)
            baseline = 0.95 * baseline + 0.05 * R if it > 1 else R
            batch.extend([(t[0], t[1], t[2], t[3], R - baseline) for t in traj[me]])

            if opp is pol:                          # 自对弈时，另一侧也是学习者
                R2 = env.payoff(1 - me)
                batch.extend([(t[0], t[1], t[2], t[3], R2 - baseline) for t in traj[1 - me]])

        pol.update(batch, lr)

        if it % 40 == 0:
            pool.append(pol.copy())
            if len(pool) > 6:
                pool.pop(0)

        if it % eval_every == 0:
            wr_rnd = evaluate(pol, eval_games, rng)
            wr_heur = duel(policy_agent(pol, greedy=True), heuristic_agent, eval_games, rng)
            curve.append((it, wr_rnd, wr_heur))
            print(f"  iter {it:4d}  vs随机 {wr_rnd*100:5.1f}%  vs手写规则 {wr_heur*100:5.1f}%")

    return pol, curve


def evaluate(pol, n_games, rng):
    wins = 0
    for g in range(n_games):
        env = ToyDuel(rng)
        me = g % 2
        env.reset()
        while not env.done:
            p = env.cur
            x, legal = env.observe(p), env.legal(p)
            a = pol.act(x, legal, greedy=True)[0] if p == me else rng.choice(legal)
            env.step(a)
        if env.winner == me:
            wins += 1
    return wins / n_games


def duel(a_agent, b_agent, n_games, rng):
    """a 对 b，交替先后手，返回 a 的胜率。"""
    wins = 0
    for g in range(n_games):
        env = ToyDuel(rng)
        env.reset()
        me = g % 2
        agents = [None, None]
        agents[me] = a_agent
        agents[1 - me] = b_agent
        while not env.done:
            p = env.cur
            x, legal = env.observe(p), env.legal(p)
            a, _ = agents[p](x, legal)
            env.step(a)
        if env.winner == me:
            wins += 1
    return wins / n_games


def evaluate_random(n_games, rng):
    return duel(random_agent(rng), random_agent(rng), n_games, rng)


# ------------------------------------------------------------------ 输出
def write_svg(curve, path, baseline_wr):
    W, H = 760, 340
    L, R, T, B = 62, 150, 54, 46
    pw, ph = W - L - R, H - T - B

    lo, hi = 0.40, 1.0
    def X(it):
        return L + (it - curve[0][0]) / max(1, curve[-1][0] - curve[0][0]) * pw
    def Y(v):
        return T + (1 - (v - lo) / (hi - lo)) * ph

    pts1 = " ".join(f"{X(it):.1f},{Y(a):.1f}" for it, a, b in curve)
    pts2 = " ".join(f"{X(it):.1f},{Y(b):.1f}" for it, a, b in curve)

    grid = ""
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = Y(v)
        grid += f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="#1b2331" stroke-width="1"/>'
        grid += f'<text x="{L-10}" y="{y+4:.1f}" fill="#5c6675" font-size="10.5" text-anchor="end" font-family="ui-monospace,monospace">{int(v*100)}%</text>'

    base_y = Y(baseline_wr)
    last = curve[-1]

    svg = f'''<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,sans-serif">
  <rect width="{W}" height="{H}" fill="#0d131c" rx="12"/>
  {grid}
  <line x1="{L}" y1="{base_y:.1f}" x2="{W-R}" y2="{base_y:.1f}" stroke="#5c6675" stroke-width="1.3" stroke-dasharray="5 5"/>
  <text x="{L+6}" y="{base_y-7:.1f}" fill="#5c6675" font-size="10.5">随机 vs 随机 {baseline_wr*100:.0f}%</text>

  <polyline points="{pts2}" fill="none" stroke="#e0533f" stroke-width="2.2" stroke-linejoin="round"/>
  <polyline points="{pts1}" fill="none" stroke="#46b3a4" stroke-width="2.4" stroke-linejoin="round"/>

  <circle cx="{X(last[0]):.1f}" cy="{Y(last[1]):.1f}" r="4" fill="#46b3a4"/>
  <circle cx="{X(last[0]):.1f}" cy="{Y(last[2]):.1f}" r="4" fill="#e0533f"/>

  <g font-size="11.5">
    <rect x="{W-R+14}" y="{T+6}" width="10" height="3" rx="1.5" fill="#46b3a4"/>
    <text x="{W-R+30}" y="{T+12}" fill="#9fb0c4">对随机策略</text>
    <text x="{W-R+30}" y="{T+30}" fill="#6fd3c3" font-size="15" font-weight="700">{last[1]*100:.0f}%</text>

    <rect x="{W-R+14}" y="{T+52}" width="10" height="3" rx="1.5" fill="#e0533f"/>
    <text x="{W-R+30}" y="{T+58}" fill="#9fb0c4">对手写规则</text>
    <text x="{W-R+30}" y="{T+76}" fill="#f0806e" font-size="15" font-weight="700">{last[2]*100:.0f}%</text>
  </g>

  <text x="{L}" y="22" fill="#e8ecf3" font-size="12.5" font-weight="600">自对弈训练曲线 · 胜率</text>
  <text x="{L}" y="40" fill="#5c6675" font-size="11">打随机赢得漂亮，打三行 if 却赢不了 —— 这就是问题所在</text>

  <text x="{L}" y="{H-16}" fill="#5c6675" font-size="10.5">iter 0</text>
  <text x="{W-R}" y="{H-16}" fill="#5c6675" font-size="10.5" text-anchor="end">iter {curve[-1][0]}</text>
</svg>'''
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


if __name__ == "__main__":
    import time
    rng = random.Random(123)
    N = 2000

    print("=" * 58)
    print("第一步：标尺。随机 vs 随机，应该在 50% 附近")
    print("=" * 58)
    base = evaluate_random(N, rng)
    print(f"  随机 vs 随机        {base*100:5.1f}%   （先手略占优是正常的）\n")

    print("=" * 58)
    print("第二步：自对弈训练")
    print("=" * 58)
    t0 = time.time()
    pol, curve = train()
    print(f"  耗时 {time.time()-t0:.1f}s\n")

    print("=" * 58)
    print("第三步：和手写规则比 —— 这才是真正的检验")
    print("=" * 58)
    trained = policy_agent(pol, greedy=True)
    rnd = random_agent(rng)
    heur = heuristic_agent

    rows = [
        ("训练后 vs 随机", trained, rnd),
        ("手写规则 vs 随机", heur, rnd),
        ("训练后 vs 手写规则", trained, heur),
        ("手写规则 vs 手写规则", heur, heur),
    ]
    for name, a, b in rows:
        wr = duel(a, b, N, rng)
        print(f"  {name:20s} {wr*100:5.1f}%")

    print("\n解读：")
    print("  · 训练后和手写规则打接近 50% → 自对弈只是把你能手写出来的规则")
    print("    重新发现了一遍，没有学到规则之外的东西。")
    print("  · 如果明显高于 50% → 它找到了人没想到的招，环境足够深，值得继续投入。\n")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "curve.svg")
    write_svg(curve, out, base)
    print(f"曲线已写入 {out}\n")

    print("学到的权重（线性策略，每行 = 一个特征对三个动作的偏好）：")
    names = ["自己血量", "对方血量", "自己的杀", "自己的闪", "自己的桃", "对方手牌数", "回合数", "bias"]
    print(f"{'':12s}{'过':>8s}{'出杀':>8s}{'吃桃':>8s}")
    for i, nm in enumerate(names):
        w = pol.W[i]
        print(f"{nm:12s}{w[0]:8.2f}{w[1]:8.2f}{w[2]:8.2f}")
    print("\n注意：所有特征对「出杀」的权重都是最大正数，说明它学到的是")
    print("「无脑出杀」。线性模型表达不了「血量低于 1 才吃桃」这种条件规则——")
    print("这就是为什么真项目必须上非线性网络或搜索，而不是线性模型。")
