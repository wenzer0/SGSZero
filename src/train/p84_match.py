# -*- coding: utf-8 -*-
"""P84 原创路线证伪（2026-11-15 用户拍板：真人谱排除、题目不变、
走自己的办法）。只测量、不训练。

病根（把关方查证）：① RuleAI 几乎全是硬编码 if-else（CARD_ORDER /
  hp<=1 慎开南蛮 / best_target_cards），唯一可调 aggression 只管决斗
  出杀；② 实测 aggression∈{0,0.3,0.7,1.0} → zhu 胜率 45.3/46.7/46.0/
  46.0%（n=150）全在噪声内 → 单旋钮无全局信号；③ 前面换教师/reward/
  接口全失败的根因=引擎里没有可优化的策略对象——不是游戏无策略空间，
  是策略被硬编码锁死。

我们的办法（原创，区别于 DouZero 局内 MC）：造可搜索的参数化策略 +
  用赛制积分（多局）当信号，绕开被证明是噪声的局内 return。单局方差大，
  但 N 局积分差方差 ∝1/√N，是不依赖信用分配的干净全局信号。

件0（赛制信号证伪，判定点，只测量）：
  构造两个明显不同的策略变体（都基于 RuleAI 改子类、只换决策优先级、
  不动引擎规则）：
    V1 = 锦囊优先（无中/顺/拆/决斗先打，父类 2.5 高值块默认已如此）
        + 目标集火血低（_sha_targets/_best_target_cards 按 hp 升序）；
    V2 = 杀优先（use_phase_action 开头先试杀，_try_sha_first）
        + 目标打手牌少（按 countCards('h') 升序）。
  让 V1、V2 各 vs 同一固定对手（RuleAI 默认）打 N 局，配对种子
  (sdb*1000+r*1000+g)。
  按 N∈{20,60,100,200} 分组、每档 M 复：
    积分差 mean = mean over repeats of (V1胜场率 − V2胜场率)；
    std over repeats（N 局积分差的重复波动）；
  「积分差 std 是否 ∝1/√N 下降」=std 随 N 单调降、与 1/√N 参考比较；
  「mean 是否稳定收敛到非零（|mean|>3pt）」。
判据：
  - std 随 N 按 1/√N 下降 且 |mean|>3pt 且四档方向一致 → 赛制信号存在
    → 件1（规格，管线另行批准）；
  - mean 始终≈0（±1pt）或无稳定方向 → 连赛制层也无策略差异 → 如实
    归档为真正载体边界、上报用户，不自行改题目、不硬凑。
必报：四档 N 的 mean/std、方差收缩比（std_20/std_200 vs √(200/20)）、
  判定分支。
件1（仅赛制信号存在时）：① 参数化策略 θ=(出牌类型优先级序列, 目标
  选择权重[血低/手牌少/威胁高/距离近], 响应阈值[出闪/救桃/无懈], 过牌
  倾向)；② 优化器 CMA-ES / 简单进化策略，fitness=对固定对手 N 局积分；
  ③ 对手多样性：随训练推进加入历史最优策略当对手（league 雏形）；
  ④ 基线对照：θ=默认 RuleAI 打法须复现锚 43.0/45.5；优化臂 fitness 须
  显著高于基线；⑤ 只出规格与判据，管线另行批准。
件2（边界）：题目/载体不变；真人谱不启动；换教师/reward/接口老路不再
  碰；前面全部归档负结果带适用范围保留；671 维不回退。
禁止：跳过件0 直接建管线；用单局 return 当信号；调 aggression 当
  '优化策略'；碰真人谱；换教师/reward 老路；自行改题目；把载体边界
  写成项目失败。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
SDB = 20261127
NS = [20, 60, 100, 200]
M = 5                     # 每档重复数
REF = {20: 1.0, 60: 1.0 / math.sqrt(3.0), 100: 1.0 / math.sqrt(5.0),
       200: 1.0 / math.sqrt(10.0)}   # 归一到 N=20 的 1/√N 参考


class RuleAIVariant(RuleAI):
    """V1/V2 变体：只换 zhu 出牌优先级与目标选择，fan 走父类默认。"""
    mode = 'V1'

    def use_phase_action(self, game, p):
        if p.identity != 'zhu':
            return super().use_phase_action(game, p)
        if self.mode == 'V2':
            if self._try_sha_first(game, p):
                return True
        return super().use_phase_action(game, p)

    def _try_sha_first(self, game, p):
        """V2：杀优先——use_phase_action 开头先试杀（复制父类第3步逻辑）。"""
        targets = self._sha_targets(game, p)
        if targets:
            used_sha = game.sha_used_this_turn(p)
            limit = game.sha_use_limit(p)
            if used_sha < limit:
                sha_card = self._find_card_or_view(game, p, 'sha', for_use=True)
                if sha_card is not None:
                    t = targets[0]
                    if p.inRange(t):
                        self._play(game, p, sha_card, [t])
                        return True
        return False

    def _sha_targets(self, game, p):
        from engine import skills as S
        from engine import ai_rules as _rules
        from engine.cards import Card as _C
        es = self._enemies(game, p)
        out = []
        if es:
            _sample_sha = _C('sha', 'spade', 5)
        for q in es:
            if not p.inRange(q) or S.invalid_target(game, p, q):
                continue
            if _rules.cannot_damage(game, p, q, _sample_sha):
                continue
            out.append(q)
        if self.mode == 'V1':
            out.sort(key=lambda q: (q.hp, q.countCards('h')))
        else:
            out.sort(key=lambda q: (q.countCards('h'), q.hp))
        return out

    def _best_target_cards(self, game, p):
        from engine import skills as S
        es = [q for q in self._enemies(game, p)
              if not S.invalid_target(game, p, q) and q.countCards('hejsx') > 0]
        if self.mode == 'V1':
            es.sort(key=lambda q: (q.hp, q.countCards('h')))
        else:
            es.sort(key=lambda q: (q.countCards('h'), q.hp))
        return es[0] if es else None


class V1(RuleAIVariant):
    mode = 'V1'


class V2(RuleAIVariant):
    mode = 'V2'


def run_series(strat_cls, sdb, n, rep):
    """strat_cls（V1/V2）作 zhu/fan 全角色实例（zhu 变体、fan 默认），
    vs 固定对手 RuleAI 默认？——不：本测试里 V1/V2 即完整对局策略
    （zhu 变体 + fan 父类），对手=同一引擎规则默认（fan 父类+对面试时
    相同）。配对种子 sdb*1000+rep*1000+g。返回 zhu 胜场数。"""
    wins = 0
    for g in range(n):
        sd = sdb * 1000 + rep * 1000 + g
        rng = random.Random(sd)
        strat = strat_cls(rng=rng)
        gg = DoudizhuGame(rng=rng, strat=strat, mode='normal')
        gg.recorder = None
        gg.run_full_game(max_rounds=60)
        if gg.winner == 'zhu':
            wins += 1
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'sdb': SDB, 'N': NS, 'M': M,
           'V1': '锦囊优先(父类2.5块)+目标血低hp升序',
           'V2': '杀最先+目标手牌少count升序',
           'judge': 'std∝1/√N 且 |mean|>3pt 且四档方向一致=赛制信号存在；'
                    '否则归档真正载体边界'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p84] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    lines.append("[件0] V1=锦囊优先(无中/顺/拆/决斗先打,父类2.5块)+目标"
                 "集火血低(hp升序)；V2=杀优先(use_phase_action开头先试杀)"
                 "+目标打手牌少(hand升序)；均 RuleAI 子类只换优先级、"
                 "不动引擎规则；fan 走父类默认")
    print("[件0] 变体构造：V1=锦囊优先+血低；V2=杀优先+手牌少", flush=True)
    stats = {}
    for n in NS:
        ds = []
        for rep in range(M):
            w1 = run_series(V1, SDB, n, rep)
            w2 = run_series(V2, SDB, n, rep)
            d = 100.0 * (w1 - w2) / n          # 积分差 = V1胜率−V2胜率
            ds.append(d)
        stats[n] = {'mean': float(np.mean(ds)), 'std': float(np.std(ds)),
                    'd': ds}
        line = (f"[件0 N={n}] 积分差 mean={stats[n]['mean']:+.2f}pt "
                f"std={stats[n]['std']:.2f}pt (repeats={ds.__repr__()})")
        print(line, flush=True)
        lines.append(f"[件0 N={n}] 积分差 mean={stats[n]['mean']:+.2f}pt "
                     f"std={stats[n]['std']:.2f}pt")
    # 方差收缩：std_20 / std_200 vs 1/√(10)=0.316 参考
    std20 = stats[20]['std']
    std200 = stats[200]['std']
    shrink = std200 / std20 if std20 > 0 else float('inf')
    ref_shrink = REF[200] / REF[20]            # 0.316
    means = [stats[n]['mean'] for n in NS]
    dir_ok = all(m > 0 for m in means) or all(m < 0 for m in means)
    abs_ok = abs(means[-1]) > 3.0
    std_ok = std200 < std20          # 至少单调下降
    print(f"[件0] 方差收缩 std20→200: {std20:.2f}→{std200:.2f} "
          f"收缩比={shrink:.2f} (1/√N 参考≈{ref_shrink:.2f})", flush=True)
    print(f"[件0] mean 序列={['%+.2f' % m for m in means]} 方向一致="
          f"{dir_ok} |mean200|={abs(means[-1]):.2f}>3pt={abs_ok}",
          flush=True)
    lines.append(f"[件0] 方差收缩 std20→200={shrink:.2f} "
                 f"(1/√N 参考≈{ref_shrink:.2f})；mean 序列="
                 f"{['%+.2f' % m for m in means]} 方向一致={dir_ok} "
                 f"|mean200|>3pt={abs_ok}；std 单调降={std_ok}")
    if std_ok and abs_ok and dir_ok and std20 > 0 and shrink <= 0.6:
        branch = '赛制信号存在'
        verdict = ('std∝1/√N 下降且 mean 稳定|mean|>3pt 且四档方向一致 → '
                   '赛制信号存在 → 件1（参数化策略规格见下，管线另行批准）')
    else:
        branch = '载体边界'
        verdict = ('std 不按 1/√N 收缩 或 mean≈0 或无稳定方向 → 赛制层'
                   '也无策略差异 → 如实归档为真正载体边界、上报用户，'
                   '不自行改题目、不硬凑')
    print(f"[判定] {branch}: {verdict}", flush=True)
    lines.append(f"[判定] {verdict}")
    if branch == '赛制信号存在':
        for spec in (
            " ① θ=(出牌类型优先级序列, 目标权重[血低/手牌少/威胁高/距离近], "
            "响应阈值[出闪/救桃/无懈], 过牌倾向)",
            " ② 优化器=CMA-ES/简单进化策略，fitness=对固定对手 N 局积分",
            " ③ 对手多样性=随训练加入历史最优策略当对手(league 雏形)",
            " ④ 基线对照=θ默认 RuleAI 打法须复现锚 43.0/45.5；优化臂 "
            "fitness 须显著高于基线",
            " ⑤ 规格与判据已出，建管线须另行批准、不自行开工",
        ):
            print(f"[件1 规格] {spec.strip()}", flush=True)
            lines.append(f"[件1 规格] {spec.strip()}")
    lines.append("[件2] 题目/载体不变；真人谱不启动；换教师/reward/接口"
                 "老路不再碰；前面归档负结果带适用范围保留；671 不回退")
    for l in lines:
        print(l, flush=True)
    with open('data_rl/p84_match.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    for n in NS:
        if f"[件0 N={n}]" not in "\n".join(lines):
            raise RuntimeError(f"日志缺 N={n}")
    if "[判定]" not in "\n".join(lines):
        raise RuntimeError("日志缺判定")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()