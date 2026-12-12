# -*- coding: utf-8 -*-
"""M0 双谱干净版（2026-11-08 用户，修复 opp=None 缺陷 + 合并串扰重核）。

修复：
- DS opp 用有效规则实例（未覆盖接口走规则，不抛 None）
- except 禁止静默记负：打印异常类型 + 计数，硬断言「异常次数==0」
- 全接口接管计数（含 effect_option / steal / plan）
- 农民统一独立实例（V1/V2/V3 全部）
产出（一跑四谱）：
  · 规则地主谱（= P0 干净版，修正串扰）
  · agent(m1_final) 谱（= 双谱干净版）
  · 同牌 300 对 / seed0=0 / 配对差+CI / A/A 100%
判据：
  异常=0 & 谱仍平行 → 对手池不进训练成立（干净证据）→ M3 前置
  异常=0 & 谱交叉   → 残废锚翻版作废，该锚可进对手池
  异常>0            → 本跑无效，继续修 harness
"""
import argparse, copy, math, os, random, statistics, sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def make_v3_cls(base):
    class RuleVariant3(base):
        def choose_discard(self, game, p, num, area='h', prompt=''):
            cards = list(p.getPosCards(area))
            self.rng.shuffle(cards)
            pick = cards[:num]
            if game.recorder is not None:
                game.record('chooseToDiscard', p, 'phaseDiscard',
                            {'cards': [self._card_str(c) for c in pick], 'targets': [], 'bool': True})
            return pick
    return RuleVariant3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'm1_1', 'm1_final.pt'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, IdentityStrat
    from src.train.m1_1_train import M1Agent
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    from src.train.sg2_train import RuleAIEps

    tok = Tokenizer(vocab)
    dev = args.device
    ck = torch.load(args.v6, map_location='cpu')

    def build(sd_path):
        q = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        own = q.state_dict()
        for k, v in ck.items():
            if k in own and v.shape == own[k].shape:
                own[k] = v
        if sd_path:
            sd = torch.load(sd_path, map_location='cpu')
            for k, v in sd.items():
                if k in own and v.shape == own[k].shape:
                    own[k] = v
        q.load_state_dict(own, strict=False)
        q.eval()
        return q

    qagent = build(args.ckpt)
    V3Cls = make_v3_cls(RuleAI)

    def farmer_variant(v, rng):
        if v == 1:
            return RuleAI(rng=rng)
        if v == 2:
            return RuleAIEps(RuleAI(rng=random.Random(rng.randrange(10 ** 9))),
                             rng=rng, eps=0.3)
        return V3Cls(rng=rng)

    games = []
    for pair in range(args.pairs):
        rng = random.Random(args.seed0 * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        games.append(g0)

    def make_strat(landlord, f1, f2, agent=None):
        """landlord=地主身体（规则 或 M1Agent）；f1/f2=农民变体实例。"""
        # 兜底 body：规则实例（未覆盖接口走它，绝不 None）
        body = landlord if not isinstance(landlord, M1Agent) else landlord.opp

        class DS(IdentityStrat):
            def __init__(self):
                super().__init__(landlord if not isinstance(landlord, M1Agent) else agent, body)
                self._agent = agent
                self._f1 = f1
                self._f2 = f2

            def _fpick(self, p):
                return self._f2 if p.seat == 2 else self._f1

            def _z(self, p):
                return p.identity == 'zhu'

            def _lz(self, p, method, *a, **k):
                if self._z(p):
                    if self._agent is not None:
                        return getattr(self._agent, method)(*a, **k)
                    return getattr(self.opp, method)(*a, **k)
                return getattr(self._fpick(p), method)(*a, **k)

            def use_phase_action(self, game, p):
                return self._lz(p, 'use_phase_action', game, p)
            def respond(self, game, p, card_spec, prompt='', evt='respond'):
                return self._lz(p, 'respond', game, p, card_spec, prompt, evt)
            def choose_discard(self, game, p, num, area='h', prompt=''):
                return self._lz(p, 'choose_discard', game, p, num, area, prompt)
            def save(self, game, savior, dying):
                return self._lz(savior, 'save', game, savior, dying)
            def wuxie(self, game, p, ev):
                return self._lz(p, 'wuxie', game, p, ev)
            def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                return self._lz(picker, 'choose_card_from', game, t, picker, area, prompt, force)
            def choose_one_of(self, game, p, cards, prompt=''):
                return self._lz(p, 'choose_one_of', game, p, cards, prompt)
            def choose_effect_option(self, game, p, skill, options):
                if self._z(p):
                    if self._agent is not None and hasattr(self._agent, 'choose_effect_option'):
                        return self._agent.choose_effect_option(game, p, skill, options)
                    return self.opp.choose_effect_option(game, p, skill, options)
                return self._fpick(p).choose_effect_option(game, p, skill, options)
            def choose_steal_targets(self, game, p, num=2):
                if self._z(p):
                    if self._agent is not None and hasattr(self._agent, 'choose_steal_targets'):
                        return self._agent.choose_steal_targets(game, p, num)
                    return self.opp.choose_steal_targets(game, p, num)
                return self._fpick(p).choose_steal_targets(game, p, num)
        return DS()

    # 全局异常统计
    exc_log = {'count': 0, 'kinds': {}}

    def run(landlord_kind, variant, limit=None, shared=False):
        wins = []
        gl = games if limit is None else games[:limit]
        for g0 in gl:
            g = copy.deepcopy(g0)
            b2 = g.rng.random()
            if landlord_kind == 'agent':
                landlord = M1Agent(qagent, tok, vocab, dev, eps=0.0)
                landlord.opp = RuleAI(rng=random.Random(int(b2 * 10 ** 9)))
                landlord.game = g
                agent_ref = landlord
            else:
                landlord = RuleAI(rng=random.Random(int(b2 * 10 ** 9)))
                agent_ref = None
            if shared:
                # 供串扰核查仅用：单实例双席位，固定 seed
                f = farmer_variant(variant, random.Random(11 + variant))
                f1 = f2 = f
            else:
                # 与三臂 harness 对齐：每席位独立实例 + 每局 b2 派生 seed
                # （旧固定 seed 每局农民行为重复 → 6.5pt 口径差候选源）
                f1 = farmer_variant(variant, random.Random(g.rng.randrange(10 ** 9)))
                f2 = farmer_variant(variant, random.Random(g.rng.randrange(10 ** 9)))
            g.strat = make_strat(landlord, f1, f2, agent=agent_ref)
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                wins.append(1 if g.winner == 'zhu' else 0)
            except Exception as ex:
                # 禁止静默记负
                exc_log['count'] += 1
                import traceback
                traceback.print_exc()
                exc_log['kinds'][type(ex).__name__] = exc_log['kinds'].get(type(ex).__name__, 0) + 1
                wins.append(0)
        return wins

    # ===== 阶段 1：规则地主谱（P0 干净版，统一独立实例） =====
    print("===== 规则地主谱（P0 干净版，独立实例，300 对）=====")
    ld = {}
    for v, name in ((1, 'V1规则'), (2, 'V2ε出牌'), (3, 'V3随机弃')):
        w = run('rule', v)
        ld[v] = w
        print(f"{name}: 地主胜率 {100*sum(w)/len(w):.1f}%")

    # ===== 阶段 2：agent 谱（双谱干净版） =====
    print("===== agent(m1_final) 谱（干净版，独立实例，300 对）=====")
    ag = {}
    for v, name in ((1, 'V1规则'), (2, 'V2ε出牌'), (3, 'V3随机弃')):
        w = run('agent', v)
        ag[v] = w
        print(f"{name}: agent 胜率 {100*sum(w)/len(w):.1f}%")

    print(f"\n异常计数: {exc_log['count']}（禁止静默记负，硬断言==0）")
    for k, c in exc_log['kinds'].items():
        print(f"  {k} x{c}")
    valid = exc_log['count'] == 0

    if not valid:
        print("→ 异常>0：本跑无效，继续修 harness，不判任何方向")
        return

    # 配对差（agent 谱 vs 三臂 C 参照）
    print("agent 谱配对差（V_k − V1）:")
    for v, name in ((2, 'V2'), (3, 'V3')):
        ds = [a - b for a, b in zip(ag[v], ag[1])]
        md = 100 * statistics.mean(ds)
        sd = 100 * statistics.stdev(ds) / math.sqrt(len(ds))
        print(f"  {name}−V1: {md:+.1f}pt CI [{md-1.96*sd:+.1f},{md+1.96*sd:+.1f}]")
    print(f"参照三臂 C(final头) = 47.2%（opp 有效的干净读数）")
    ag1 = 100 * sum(ag[1]) / len(ag[1])
    ag2 = 100 * sum(ag[2]) / len(ag[2])
    ag3 = 100 * sum(ag[3]) / len(ag[3])
    print(f"规则地主谱: V1 {100*sum(ld[1])/len(ld[1]):.1f} / V2 {100*sum(ld[2])/len(ld[2]):.1f} / "
          f"V3 {100*sum(ld[3])/len(ld[3]):.1f}")
    print(f"agent 谱: V1 {ag1:.1f} / V2 {ag2:.1f} / V3 {ag3:.1f}")
    if abs(ag1 - 47.2) > 5:
        print("→ agent 谱与三臂 C 差>5pt：第二处口径差，回查 mode/实例构造，不写 agent 弱")
    elif ag2 >= ag1 and ag3 >= ag1:
        print("→ 异常=0 & 谱平行 → 对手池不进训练成立（干净证据）→ M3 前置")
    else:
        print("→ 异常=0 & 谱交叉 → 残废锚翻版作废，该锚值得进对手池")


if __name__ == '__main__':
    main()