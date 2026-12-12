# -*- coding: utf-8 -*-
"""M2 最小闭环（第一步，沿用 v6 身体，9 接口后移）。

框架切换（用户 2026-11-07 拍板）：
  M1b 三层根因全是 TD bootstrap 症状 → 换 MC return + 三锚自对弈 + REINFORCE 加权分类
  - 回报：整局 z(±1)，MC return 广播到该局所有决策步；不 shaping/不折扣/不 αz/r_dense
         （明确标注：这是换框架后的常数回报，与 R6 TD 下常数广播不同）
  - 损失：REINFORCE 式加权分类 —— 赢抬所选 logit、输压低（CE(logits, chosen)·(-z)）
  - 后继价值：整环去掉，不做 bootstrap、不用 tnet
  - 对手池（3 锚）：规则 AI 固定锚 / v6 快照 / 当前策略上一代快照，周期更新

冒烟硬验收（500 局）：
  ① 三锚各自被采样到、当前代快照周期更新
  ② 所选动作 logit 在赢/输局批次上梯度方向相反（z 真进梯度的硬证据）
  ③ 规则锚胜率口径与 v6 48% 可对齐（同一配对 harness）
  ④ A/A 100%；冻结策略若变明确报出

出口判据（写死，沿用）：对固定规则锚胜率随代数单调上升且不塌；600 对 + 六项必报 + A-A 100%。
前 2~3 代不动 → 回查回报方差/有效样本量（方差主导 → 加 CPU 多进程 actor），禁止改 reward。

用法: python src/train/m2_min.py --gens 4 --games-per-gen 800 --eval-pairs 300
"""
import argparse
import copy
import math
import os
import random
import statistics
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ---------- 决策捕获（地主 use_phase 接管，其余走规则体） ----------
class MCAgent:
    """地主 use_phase 走 v6 身体：softmax 采样 + 记录 (logits, chosen_idx)。
    终局 z 广播前收集每步 logits；respond/discard/wuxie 走规则（规则体决策）。"""

    def __init__(self, qnet, tok, vocab, dev='cuda', tau=0.3, eps=0.05):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.dev = dev
        self.tau = tau
        self.eps = eps
        self.opp = None          # 规则体（执行出牌/其余决策）
        self.game = None
        self.step_logs = []      # 每局收集: list of (t,m,hp,lm,chosen_idx)
        self.pass_cnt = 0        # 观测项：本局 pass 次数
        self.dec_cnt = 0         # 观测项：本局决策次数
        self._init_done = False

    # ---- 委托其余决策给规则体 ----
    def __getattr__(self, name):
        opp = self.__dict__.get('opp')
        if opp is None:
            raise AttributeError(name)
        return getattr(opp, name)

    # ---- use_phase：采样 + 记录 ----
    def use_phase_action(self, game, p):
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        opp = self.opp
        if p.identity != 'zhu':
            return opp.use_phase_action(game, p)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return opp.use_phase_action(game, p)
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 25), dtype=torch.long).to(self.dev)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        lm[0, 24] = 1   # pass 恒合法
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0].clone()
        # 2026-11-08 温度一致性（第三次出现）：训练 tau=0.3 接近随机 vs 部署 argmax。
        # 改为 argmax + 少量 ε 探索（与部署同口径）；Q 极差中位 0.158/tau0.3≈0.5=乱打。
        if game.rng.random() < getattr(self, 'eps', 0.05):
            legal_idx = [j for j in range(25) if lm[0, j].item() == 1]
            chosen = game.rng.choice(legal_idx) if legal_idx else int(q.argmax().item())
        else:
            chosen = int(q.argmax().item())
        self.dec_cnt += 1
        if chosen == 24:
            self.pass_cnt += 1
        # 记录（CPU 副本，局末统一重新前向折算 loss——q 是 no_grad 产物不能回传）
        self.step_logs.append((t.detach().cpu(), m.detach().cpu(),
                               hp.detach().cpu(), lm.detach().cpu(), chosen))
        if chosen == 24:
            return False
        if chosen >= len(hand_sorted):
            return opp.use_phase_action(game, p)
        chosen_c = hand_sorted[chosen]
        card = Card(chosen_c.get('name'), chosen_c.get('suit') or 'spade',
                    chosen_c.get('number') or 1)
        if card.cardtype == 'equip':
            return opp._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return opp._use_phased(game, p, card, [p])
        tgts = []
        for qq in game.alive_players():
            if qq is p:
                continue
            try:
                ok, _ = game.can_use(p, card, [qq], as_card=card)
            except Exception:
                ok = False
            if ok:
                tgts.append(qq)
        if not tgts:
            return opp.use_phase_action(game, p)
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return opp.use_phase_action(game, p)
        try:
            game.use_card(p, phys, [tgts[0]])
            return True
        except Exception:
            return opp.use_phase_action(game, p)


class FrozenStateConvNet(torch.nn.Module):
    """M2 状态条件残差头（2026-11-08 第 1 步主变量，B 容量诊断坐实后）：
    base=v6 全冻结；用 forward hook 捕获 base 内部 norm(hh) 表征（B, n_cand, d），
    过零初始化 MLP → (B, n_cand) 残差加到 q；pass 槽残差用可训常数。
    - 状态条件（读局面，非 25 个全局常数）
    - 末层零初始化 ⇒ 起点严格等于 v6（eval-only 47.5% 复现）
    - 与 M1a 方案 C 的 m1a_head(cat([norm(hh), dt])) 同构（现成零件）"""

    def __init__(self, base_qnet, d_model=512):
        super().__init__()
        object.__setattr__(self, '_base', base_qnet)
        for p in self._base.parameters():
            p.requires_grad = False
        # 状态条件残差头：norm(hh) (.., d) → 1 维每槽残差；零初始化保证起点=v6
        self.conv = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model),
            torch.nn.ReLU(),
            torch.nn.Linear(d_model, 1),
        )
        for m in self.conv.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.data.zero_()
                m.bias.data.zero_()
        self.pass_res = torch.nn.Parameter(torch.zeros(1))   # pass 槽残差
        self._captured = []   # hook 捕获的 norm(hh)
        self._hook = self._base.norm.register_forward_hook(self._hook_fn)
        self._frozen_probe = []

    def _hook_fn(self, module, inp, out):
        # 捕获 norm(hh)（use_phase 24 槽；q_pass 的 norm(hs) 是 1 槽，忽略）
        self._captured.append(out)

    def forward(self, *a, **k):
        self._captured.clear()
        q = self._base(*a, **k)                 # (B,25) 含 mask/pass
        nhh = None
        for c in self._captured:
            if c.size(1) >= 2:                  # 24 槽的 norm(hh)
                nhh = c
                break
        if nhh is not None:
            res = self.conv(nhh).squeeze(-1)    # (B, n_cand)
            q = q.clone()
            q[:, :res.size(1)] = q[:, :res.size(1)] + res
        q[:, 24:] = q[:, 24:] + self.pass_res
        return q

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.__dict__.get('_base')
            if base is not None and hasattr(base, name):
                return getattr(base, name)
        raise AttributeError(name)


# 别名兼容（旧 delta 类保留名，避免破坏引用；main 改用它）
FrozenDeltaQNet = FrozenStateConvNet


def _snapshot(game, p):
    from src.train.sg2_train import _snapshot as _s
    return _s(game, p)


def _enc(rec, tok, vocab, dev):
    from src.train.sg2_train import _enc as _e
    return _e(rec, tok, vocab, dev)


# ---------- 对手锚 ----------
class AnchorStrat:
    """三锚：'rule'=规则AI / 'v6'=v6快照 argmax / 'gen'=上一代快照 argmax。
    非地主身份直接委托规则体（只测地主行为与锚对打）。"""

    def __init__(self, qnet, tok, vocab, kind, dev='cuda'):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.kind = kind
        self.dev = dev
        self.opp = None

    def __getattr__(self, name):
        return getattr(self.opp, name)

    def use_phase_action(self, game, p):
        if self.kind == 'rule' or self.qnet is None:
            return self.opp.use_phase_action(game, p)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return self.opp.use_phase_action(game, p)
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 25), dtype=torch.long).to(self.dev)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        lm[0, 24] = 1
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        best = int(q.argmax().item())
        if best == 24:
            return False
        if best >= len(hand_sorted):
            return self.opp.use_phase_action(game, p)
        c0 = hand_sorted[best]
        card = Card(c0.get('name'), c0.get('suit') or 'spade', c0.get('number') or 1)
        opp = self.opp
        if card.cardtype == 'equip':
            return opp._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return opp._use_phased(game, p, card, [p])
        tgts = []
        for qq in game.alive_players():
            if qq is p:
                continue
            try:
                ok, _ = game.can_use(p, card, [qq], as_card=card)
            except Exception:
                ok = False
            if ok:
                tgts.append(qq)
        if not tgts:
            return opp.use_phase_action(game, p)
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            return opp.use_phase_action(game, p)
        try:
            game.use_card(p, phys, [tgts[0]])
            return True
        except Exception:
            return opp.use_phase_action(game, p)


# ---------- 训练 ----------
def spearman_rho(x, y):
    """手写 Spearman（ties 平均秩），x/y 等长 list。"""
    def ranks(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j+1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j+1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    if n < 2:
        return 0.0
    mx, my = sum(rx)/n, sum(ry)/n
    num = sum((a-mx)*(b-my) for a, b in zip(rx, ry))
    d1 = (sum((a-mx)**2 for a in rx) ** 0.5)
    d2 = (sum((b-my)**2 for b in ry) ** 0.5)
    return num / (d1*d2) if d1 and d2 else 0.0


def mc_policy_loss(steps, z, qnet, dev, z_baseline=0.0, c_scale=None):
    """优势加权分类（2026-11-08 第四轮：负侧 C 自适应消 π_a 饱和）：
    正侧 A>0:  loss = A · mean(CE(q, chosen))            （抬赢局所选动作）
    负侧 A<0:  loss = |A| · mean(clamp(C − CE(q, chosen), 0, C))
    - C = 该代正侧 CE 均值（代级预计算，零手写超参；梯度尺度与正侧同量级）
    - 梯度：正侧 ∝|A|(1−π_a)、负侧 ∝|A|(1−π_a) —— 不乘 π_a，消 10~40x log(1-π) 饱和
    - 有界：0 ≤ loss_neg ≤ |A|·C；方向：推 CE 增大 = 压低 π_a
    - b = 该代 z 均值（赢率漂移监测对象）
    注意：对 (t,m,hp,lm) 重新前向（eval 下、保留梯度）拿 logits。"""
    A = z - z_baseline
    if len(steps) == 0:
        return None, 0
    loss = torch.zeros((), device=dev)
    n = 0
    for t, m, hp, lm, chosen in steps:
        tt = t.to(dev)
        mm = m.to(dev)
        hh = hp.to(dev)
        ll = lm.to(dev)
        q = qnet(tt, mm, hh, ll)[0]
        th = torch.tensor(chosen, device=dev)
        ce = torch.nn.functional.cross_entropy(q.unsqueeze(0), th.unsqueeze(0))
        if A > 0:
            l = ce
        elif A < 0:
            c = c_scale if c_scale is not None else 1.0
            l = torch.clamp(c - ce, min=0.0, max=c)
        else:
            l = torch.zeros((), device=dev)
        loss = loss + l
        n += 1
    if n == 0:
        return None, 0
    if A == 0:
        return None, n
    return (abs(A) * loss / n, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', type=int, default=4)
    ap.add_argument('--games-per-gen', type=int, default=800)
    ap.add_argument('--eval-pairs', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--tau', type=float, default=0.3)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--eval-only', action='store_true',
                    help='加载 v6 后不训练，直接 eval（诊断：区分 eval harness 与训练影响）')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'm2_min'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    os.makedirs(args.out, exist_ok=True)
    tok = Tokenizer(vocab)
    dev = args.device
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    # 护拦① held-out 状态池（≥40 个真实决策状态，跨代不变；真实 legal_mask）。
    # 旧实现只取 1 个状态且 legal_mask 只开 pass → 24 槽全 -1e9 → ρ 恒 1.0（第七次假通过）。
    held_pool = []
    _hr = random.Random(args.seed0 * 7 + 7)
    _hb = RuleAI(rng=_hr)
    _hg = DoudizhuGame(rng=_hr, strat=_hb, mode='normal')
    _hg.setup()
    from src.train.sg2_train import _snapshot as _snH, _enc as _enH
    from engine.shared_legal import compute_legal_mask
    try:
        for _gi2 in range(10):   # 跑 10 局规则自对弈收集地主 use_phase 决策点
            _hr2 = random.Random(args.seed0 * 7 + _gi2 + 100)
            _hb2 = RuleAI(rng=_hr2)
            _gg = DoudizhuGame(rng=_hr2, strat=_hb2, mode='normal')
            _gg.setup()
            _orig_up = _hb2.use_phase_action
            def _up_coll(game, p):
                if p.identity != 'zhu':
                    return _orig_up(game, p)
                _rec = _snH(game, p)
                _st = _rec['state']
                _hs = sorted(_st['hand'], key=lambda c: (c.get('number') or 0,
                                                         str(c.get('suit') or ''),
                                                         str(c.get('name'))))
                _e = _enH(_rec, tok, vocab, dev)
                if _e is not None and _hs:
                    _t, _m, _hp = _e
                    _leg = compute_legal_mask(game, p, _hs)
                    _lm = torch.zeros((1, 25), dtype=torch.long).to(dev)
                    for j in range(min(len(_leg), 24)):
                        _lm[0, j] = _leg[j]
                    _lm[0, 24] = 1
                    held_pool.append((_t.cpu(), _m.cpu(), _hp.cpu(), _lm.cpu()))
                return _orig_up(game, p)
            _hb2.use_phase_action = _up_coll
            _gg.strat = _hb2
            _gg.recorder = None
            try:
                _gg.run_full_game(max_rounds=60)
            except Exception:
                pass
            if len(held_pool) >= 40:
                break
    except Exception:
        held_pool = []
    print(f"护栏① held-out 状态池: {len(held_pool)} 个真实决策状态"
          + ("（<40，护栏可能不敏感）" if 0 < len(held_pool) < 40 else ""), flush=True)
    # 起点：v6 全量（含 q_head/pass_bias —— v6 身体直接可出牌）
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own)
    qnet.eval()
    # 冻结护栏：包 wrapper，base 冻结 + 25 维零初始化 delta；opt 只接 delta
    qnet = FrozenDeltaQNet(qnet).to(dev)
    opt = torch.optim.Adam(list(qnet.conv.parameters()) + [qnet.pass_res], lr=args.lr)

    # 2026-11-08：v6/gen 农民锚撤销（单锚纯规则），锚有效性检验坐实 v6 当农民 -22pt

    def new_base(rng):
        return RuleAI(rng=rng)

    # 单步梯度符号断言（硬）：赢局 d(loss)/d(q_chosen) < 0（下降抬 chosen）、输局 > 0（下降压低）
    def assert_grad_sign():
        qnet.zero_grad()
        # 固定输入：dummy state（用真实编码太绕，这里直接起一个小 batch 走真实 forward）
        # 构造 win/输两个 loss，检查 chosen logit 处梯度符号
        from engine.mode_doudizhu import DoudizhuGame
        from engine.ai import RuleAI
        from src.train.sg2_train import IdentityStrat
        rng = random.Random(424242)
        base = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g0.setup()
        base2 = RuleAI(rng=random.Random(rng.randrange(10**9)))
        from src.train.sg2_train import _snapshot as _sn, _enc as _en
        zhu = next(x for x in g0.players if x.identity == 'zhu')
        rec = _sn(g0, zhu)
        e = _en(rec, tok, vocab, dev)
        if e is None:
            return True
        t, m, hp = e
        # 真实 legal_mask（与主训练一致——旧 lm 只开 pass 槽让其余全 -1e9 → CE 全饱和 → 断言作废）
        from engine.shared_legal import compute_legal_mask
        hs = sorted(rec['state']['hand'], key=lambda c: (c.get('number') or 0,
                                                         str(c.get('suit') or ''),
                                                         str(c.get('name'))))
        leg = compute_legal_mask(g0, zhu, hs)
        lm = torch.zeros((1, 25), dtype=torch.long).to(dev)
        for j in range(min(len(leg), 24)):
            lm[0, j] = leg[j]
        lm[0, 24] = 1
        choices = list(range(min(24, len(hs) + 1)))
        for zz in (1.0, -1.0):
            for cc in choices:
                if cc >= 24 or lm[0, cc].item() == 0:
                    continue
                qnet.zero_grad()
                q = qnet(t, m, hp, lm)[0]
                q.retain_grad()   # q 是中间张量，须 retain 才可读 grad
                if zz > 0:
                    loss = (zz) * torch.nn.functional.cross_entropy(
                        q.unsqueeze(0), torch.tensor([cc], device=dev))
                else:
                    # 负侧：C 自适应 clamp(C−CE,0,C)，|A|=|-1|=1
                    ce_c = torch.nn.functional.cross_entropy(
                        q.unsqueeze(0), torch.tensor([cc], device=dev))
                    loss = 1.0 * torch.clamp(1.0 - ce_c, min=0.0, max=1.0)
                loss.backward()
                gv = q.grad[cc].item() if q.grad is not None else 0.0
                pi_a = torch.softmax(q, dim=-1)[cc].item()
                expect_neg = zz > 0
                # 输局: dL/dq_a 对 clamp(C−CE,0,C) 求导 = -|A|(-1)(π_a-1) 符号恒 ≥0
                ok = (gv < 0) if expect_neg else (gv >= 0)
                if not ok:
                    print(f"[断言失败] z={zz} chosen={cc} grad={gv:+.4f} π={pi_a:.4f} "
                          f"期望 {'<0(赢抬)' if expect_neg else '≥0(输压,π=0饱和)'}", flush=True)
                    return False
        # 有界性：clamp(C−CE,0,C) ≤ C 有限；π→1 (CE→0) 时 loss→|A|·C 有限
        # 梯度范数比（硬验收①）：固定状态上对比正侧/负侧全网络梯度范数。
        # 注意 clamp(C−CE,0,C) 在 CE≥C 的槽上为 0（该动作已够低，不压）——饱和槽不计入。
        # 有效槽（CE<C）两侧梯度都 ≈ |A|(1−π_a)，比值应 ∈ [0.5,2.0]。
        c_fix = 2.5   # 覆盖正常 CE 范围（π_a≈0.2 → CE≈1.6），保证多数槽有效
        # 遍历全部 24 槽选 CE<c_fix 的作梯度比（旧 choices=[0,24] 只有 1 槽易饱和）
        valid_cc = []
        with torch.no_grad():
            qq0 = qnet(t, m, hp, lm)[0]
            for cc0 in range(min(24, qq0.size(0))):
                cc0t = torch.tensor([cc0], device=dev)
                ce0 = torch.nn.functional.cross_entropy(qq0.unsqueeze(0), cc0t).item()
                if ce0 < c_fix:
                    valid_cc.append(cc0)
        if len(valid_cc) < 2:
            print(f"[断言失败] 有效槽 <2（共找到 {len(valid_cc)}），无法验梯度比", flush=True)
            return False
        test_cc = valid_cc[:3]
        ok_ratio = 0
        sat_cc = 24 - len(valid_cc)
        for cc in test_cc:
            qnet.zero_grad()
            qq = qnet(t, m, hp, lm)[0]
            th = torch.tensor([cc], device=dev)
            ce = torch.nn.functional.cross_entropy(qq.unsqueeze(0), th)
            if ce.item() >= c_fix:
                sat_cc += 1
                continue
            g_win = 0.0
            # 每次 backward 都重新前向（同一张量两次 backward 会报图已释放）
            qnet.zero_grad()
            qq1 = qnet(t, m, hp, lm)[0]
            ce1 = torch.nn.functional.cross_entropy(qq1.unsqueeze(0),
                                                    torch.tensor([cc], device=dev))
            (1.0 * ce1).backward()
            g_win = sum(p.grad.norm().item() ** 2 for p in qnet.parameters()
                        if p.grad is not None) ** 0.5
            qnet.zero_grad()
            qq2 = qnet(t, m, hp, lm)[0]
            ce2 = torch.nn.functional.cross_entropy(qq2.unsqueeze(0),
                                                    torch.tensor([cc], device=dev))
            ll2 = abs(-1.0) * torch.clamp(c_fix - ce2, min=0.0, max=c_fix)
            ll2.backward()
            g_lose = sum(p.grad.norm().item() ** 2 for p in qnet.parameters()
                         if p.grad is not None) ** 0.5
            r = g_lose / max(1e-9, g_win)
            print(f"  梯度范数比(负/正) chosen={cc}: {r:.2f}", flush=True)
            if 0.5 <= r <= 2.0:
                ok_ratio += 1
            else:
                print(f"[断言失败] 两侧梯度范数比 {r:.2f} 不在 [0.5,2.0] → 尺度失衡", flush=True)
                return False
        print(f"  有效槽 {ok_ratio} / 饱和 {sat_cc}", flush=True)
        return True
    if not assert_grad_sign():
        print("梯度符号断言失败：实现仍学反，终止（不算实验结论）", flush=True)
        sys.exit(3)

    # ---------- 冒烟 + 训练 ----------
    gen_wr = []
    wins_by_gen = {}
    gen0_net = copy.deepcopy(qnet)   # 累计 ρ 基准（gen_k vs gen0）
    gen0_net.eval()
    if args.eval_only:
        wr0 = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, args.seed0, dev, args.v6)
        print(f"[M2 eval-only] v6 加载后不训练，对规则锚 {wr0['wr']:.1f}% "
              f"(pairs={args.eval_pairs})", flush=True)
        return
    # 零漂移硬验收：训练前冻结部分（base）50 个固定状态输出快照，训练后 max 差必须=0
    _frozen_probe_in = []
    _hr9 = random.Random(999)
    for _pp in range(50):
        _hb9 = RuleAI(rng=random.Random(_hr9.randrange(10**9)))
        _gg9 = DoudizhuGame(rng=random.Random(_hr9.randrange(10**9)), strat=_hb9, mode='normal')
        try:
            _gg9.setup()
            from src.train.sg2_train import _snapshot as _sn9, _enc as _en9
            _pz9 = next(x for x in _gg9.players if x.identity == 'zhu')
            _rec9 = _sn9(_gg9, _pz9)
            _e9 = _en9(_rec9, tok, vocab, dev)
            if _e9 is not None:
                _frozen_probe_in.append(_e9)
        except Exception:
            pass
    _probe_out0 = []
    with torch.no_grad():
        for _tt, _mm, _hh in _frozen_probe_in:
            _lm9 = torch.zeros((1, 25), dtype=torch.long).to(dev)
            _lm9[0, 24] = 1
            _probe_out0.append(qnet._base(_tt, _mm, _hh, _lm9).detach().cpu())
    for gen in range(args.gens):
        t0 = time.time()
        # ρ 护栏比较对象：代初快照（本代表末 vs 本代开始前）。
        # 不能用代末 prev_net——它在 opt.step() 之后复制，与当前权重相同 → ρ 恒 1.0（第八次假通过）。
        gen_start = copy.deepcopy(qnet)
        gen_start.eval()
        n_loss = n_games = 0
        loss_sum = 0.0
        zs = []
        game_logs = []
        agent_pool = []          # 观测项：本代全部 agent（pass 率用）
        kind_cnt = {}
        kind_win = {}
        all_chosen = []
        for gi in range(args.games_per_gen):
            rng = random.Random(args.seed0 * 100000 + gen * 10000 + gi)
            # 2026-11-08 单锚化：农民恒为纯规则 AI（v6/gen 农民锚撤销——
            # 锚有效性检验坐实 v6 当农民 -22pt，混锚 baseline 还把梯度偏向弱锚）。
            kind = 'rule'
            kind_cnt[kind] = kind_cnt.get(kind, 0) + 1
            base = new_base(rng)
            agent = MCAgent(qnet, tok, vocab, dev, tau=args.tau)
            agent.opp = base
            agent.game = rng
            agent_pool.append(agent)
            from src.train.sg2_train import IdentityStrat
            class M2Strat(IdentityStrat):
                def use_phase_action(self, game, p):
                    if p.identity == 'zhu':
                        return self.agent.use_phase_action(game, p)
                    return self.opp.use_phase_action(game, p)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            agent.game = g
            g.strat = M2Strat(agent, base)   # 农民=base（规则）
            g.recorder = None
            try:
                res = g.run_full_game(max_rounds=100)
            except Exception:
                continue
            z = 1.0 if res['winner'] == 'zhu' else -1.0
            zs.append(z)
            kind_win[kind] = kind_win.get(kind, 0) + int(z > 0)
            if agent.step_logs:
                game_logs.append((agent.step_logs, z))
            agent.step_logs = []
            n_games += 1
        z_baseline = statistics.mean(zs) if zs else 0.0
        # 有效样本量：进梯度的局数按赢/输拆分（正侧 A>0 / 负侧 A<0）
        eff_win = sum(1 for _lg, _z in game_logs if (_z - z_baseline) > 0)
        eff_lose = sum(1 for _lg, _z in game_logs if (_z - z_baseline) < 0)
        # C = 该代正侧（赢局）CE 均值：负侧 clamp 缩放尺（代级预计算，no_grad）
        _ce_list = []
        with torch.no_grad():
            for _lg, _z in game_logs:
                if (_z - z_baseline) <= 0:
                    continue
                for t, m, hp, lm, chosen in _lg:
                    q = qnet(t.to(dev), m.to(dev), hp.to(dev), lm.to(dev))[0]
                    _ce_list.append(
                        torch.nn.functional.cross_entropy(
                            q.unsqueeze(0), torch.tensor([chosen], device=dev)).item())
        c_scale = statistics.median(_ce_list) if _ce_list else 1.0   # median 防单条极端 CE 污染
        # 观测项：本代 pass 率（空过率，v6 校准 12%）
        pass_sum = sum(getattr(_ag, 'pass_cnt', 0) for _ag in agent_pool)
        dec_sum = sum(getattr(_ag, 'dec_cnt', 0) for _ag in agent_pool)
        pass_rate = 100.0 * pass_sum / max(1, dec_sum)
        _theta_before = copy.deepcopy(qnet.state_dict())
        grad_norms = []
        for sel_logs, z in game_logs:
            loss, n = mc_policy_loss(sel_logs, z, qnet, dev, z_baseline=z_baseline,
                                      c_scale=c_scale)
            if loss is not None:
                opt.zero_grad()
                loss.backward()
                gn = sum(p.grad.norm().item() ** 2 for p in qnet.parameters()
                         if p.grad is not None) ** 0.5
                grad_norms.append(gn)
                opt.step()
                loss_sum += loss.item()
                n_loss += n
            with torch.no_grad():
                for t, m, hp, lm, chosen in sel_logs:
                    q = qnet(t.to(dev), m.to(dev), hp.to(dev), lm.to(dev))[0]
                    all_chosen.append(q[chosen].item())
        _theta_after = qnet.state_dict()
        delta_t = sum((_theta_after[k].float() - _theta_before[k].float()).norm().item()
                      for k in _theta_after)
        # 统一 seed：跨代同牌（seed0 固定不自增 gen）——旧 args.seed0+gen 每代换牌混牌力方差
        win_list = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, args.seed0, dev,
                                args.v6)
        wr = win_list['wr']
        wins_by_gen[gen] = win_list['wins']
        # 护拦①：held_pool 跨状态排序 ρ（本代表末 vs 本代开始前 gen_start）。
        # 发散护栏：只防排序被冲垮，不是有效性证据（上轮恒 1.0 = 自比，第八次假通过，已修）。
        if held_pool and gen >= 1:
            rhos = []
            with torch.no_grad():
                for _ht, _hm, _hh, _hl in held_pool:
                    qc = qnet(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0].cpu().tolist()
                    qp = gen_start(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0].cpu().tolist()
                    rhos.append(spearman_rho(qc, qp))
            rho_mean = statistics.mean(rhos)
            rho_min = min(rhos)
            print(f"  护拦① ρ(代末vs代初) 跨{len(rhos)}状态: 均值 {rho_mean:.4f} / 最小 {rho_min:.4f}",
                  flush=True)
            if rho_min < 0.80:
                print(f"[G1] ρ 最小 {rho_min:.3f} < 0.80 → 排序被冲垮，终止", flush=True)
                sys.exit(5)
        gen_wr.append({'wr': wr, 'chosen': (statistics.mean(all_chosen)
                                            if all_chosen else float('nan'))})
        mch = gen_wr[-1]['chosen']
        mean_loss = loss_sum / max(1, n_loss)
        kind_wr = {k: 100.0 * kind_win.get(k, 0) / max(1, kind_cnt.get(k, 1))
                   for k in kind_cnt}
        gnorm = statistics.mean(grad_norms) if grad_norms else float('nan')
        wr_rate = 100.0 * sum(1 for x in zs if x > 0) / max(1, len(zs))
        # 累计 ρ(gen_k vs gen0)：排序有没有动的机制层量（负侧生效先行判据）
        if held_pool and gen >= 1:
            rhos_c = []
            with torch.no_grad():
                for _ht, _hm, _hh, _hl in held_pool:
                    qc = qnet(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0].cpu().tolist()
                    q0 = gen0_net(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0].cpu().tolist()
                    rhos_c.append(spearman_rho(qc, q0))
            rho_c_mean = statistics.mean(rhos_c)
            rho_c_min = min(rhos_c)
        else:
            rho_c_mean = rho_c_min = float('nan')
        pb = qnet.pass_bias.item()
        print(f"[M2 gen{gen}] 局数 {n_games} | 锚 {dict(kind_cnt)} | 分锚胜率 {kind_wr} | "
              f"有效样本 赢{eff_win}/输{eff_lose} | 赢率 {wr_rate:.0f}% | "
              f"pass率 {pass_rate:.1f}% | pass_bias {pb:+.4f} | "
              f"loss {mean_loss:+.4f} | chosen {mch:+.3f} | "
              f"z基线 {z_baseline:+.3f} | 累计ρ {rho_c_mean:.4f}/{rho_c_min:.4f} | "
              f"grad_norm {gnorm:.4f} | Δθ {delta_t:.4f} | 对规则锚 {wr:.1f}% "
              f"({time.time()-t0:.0f}s)",
              flush=True)
        if mean_loss < 0:
            print(f"[G2] loss 为负 {mean_loss:+.4f} → 无界项漏网，终止", flush=True)
            sys.exit(4)
        # pass 率硬停（判据 12±5 = [7,17]，越界即停——第十次假通过教训）
        if not (7.0 <= pass_rate <= 17.0):
            print(f"[G3] pass率 {pass_rate:.1f}% 越界 [7,17] → 空过率失控，终止", flush=True)
            sys.exit(6)
        # pass 槽 gap（相对 top-1 手牌槽）
        pass_gap = float('nan')
        pass_top = float('nan')
        pass_q = float('nan')
        if held_pool:
            gaps, tops, pqs = [], [], []
            with torch.no_grad():
                for _ht, _hm, _hh, _hl in held_pool[:20]:
                    qq = qnet(_ht.to(dev), _hm.to(dev), _hh.to(dev), _hl.to(dev))[0]
                    top_hand = max(qq[j].item() for j in range(24) if _hl[0, j].item() == 1)
                    gaps.append(top_hand - qq[24].item())
                    tops.append(top_hand)
                    pqs.append(qq[24].item())
            pass_gap = statistics.mean(gaps)
            pass_top = statistics.mean(tops)
            pass_q = statistics.mean(pqs)
        print(f"  pass gap {pass_gap:+.3f} = top_hand {pass_top:+.3f} - pass {pass_q:+.3f}",
              flush=True)
        # 旧护栏①（chosen logit 绝对值）已删——不可比代理量+logit 尺度自由漂移，
        # 胜率正常也误触发（gen3 47.3% 被 -94143 伪停）。发散判据只用 held-out 排序 ρ。
        torch.save(qnet.state_dict(), os.path.join(args.out, 'm2_final.pt'))
    print("SAVED", os.path.join(args.out, 'm2_final.pt'), flush=True)
    # 零漂移验证（v6 冻结部分训练后 max 差 = 0.00，M1b 铁律恢复）
    _maxdiff = 0.0
    with torch.no_grad():
        for i, (_tt, _mm, _hh) in enumerate(_frozen_probe_in):
            if i >= len(_probe_out0):
                break
            _lm9 = torch.zeros((1, 25), dtype=torch.long).to(dev)
            _lm9[0, 24] = 1
            _out1 = qnet._base(_tt, _mm, _hh, _lm9).detach().cpu()
            _maxdiff = max(_maxdiff, (_out1 - _probe_out0[i]).abs().max().item())
    print(f"零漂移断言：冻结部分训练前后 max 输出差 = {_maxdiff:.6f} "
          f"→ {'PASS (0.00)' if _maxdiff == 0.0 else 'FAIL'}",
          flush=True)
    if _maxdiff != 0.0:
        print("冻结失效：base 权重被改，终止", flush=True)
        sys.exit(7)

    # ---------- 跨代配对分析（同牌：seed0 固定，gen 间逐 pair 配对） ----------
    def _pair_diff(base_wins, k_wins):
        ds = [k - b for b, k in zip(base_wins, k_wins)]
        md = statistics.mean(ds)
        se = statistics.stdev(ds) / math.sqrt(len(ds)) if len(ds) > 1 else 0.0
        return md, md - 1.96 * se, md + 1.96 * se
    if len(wins_by_gen) >= 2:
        g0_wins = wins_by_gen[0]
        print("===== 跨代配对（同牌 seed0 固定，每代同 300 对）=====")
        pairs_n = len(g0_wins)
        for k in sorted(wins_by_gen):
            if k == 0:
                continue
            kw = wins_by_gen[k]
            md, lo, hi = _pair_diff(g0_wins, kw)
            print(f"gen{k} − gen0 配对胜率差: {100*md:+.1f}pt | "
                  f"95%CI [{100*lo:+.1f}, {100*hi:+.1f}] | N={pairs_n}", flush=True)
        # 线性斜率（以 gen 为 x，配对 diff 为 y）
        xs = sorted(wins_by_gen)
        ys = [_pair_diff(wins_by_gen[0], wins_by_gen[k])[0] for k in xs]
        if len(xs) >= 3:
            xm, ym = statistics.mean(xs), statistics.mean(ys)
            slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) /                 max(1e-9, sum((x - xm) ** 2 for x in xs))
            resid = sum((y - (ym + slope * (x - xm))) ** 2 for x, y in zip(xs, ys))
            se_slope = (resid / max(1, len(xs) - 2)) ** 0.5 /                 max(1e-9, sum((x - xm) ** 2 for x in xs)) ** 0.5
            print(f"斜率(对规则锚, 每代 pt/代): {100*slope:+.2f} ± {100*1.96*se_slope:.2f} "
                  f"| CI 下界 {100*(slope-1.96*se_slope):+.2f}pt/代", flush=True)
            if slope - 1.96 * se_slope > 0:
                print("→ 斜率 CI 下界 > 0：同牌配对揭示真实增益，继续加代数", flush=True)
            else:
                print("→ 斜率 CI 含 0：随代无显著增益（需结合分锚胜率判定是否自我克隆）", flush=True)
        else:
            print("代次 <3，斜率不可算", flush=True)


def eval_vs_rule(qnet, tok, vocab, pairs, seed, dev, v6_path):
    """对固定规则锚 600/300 对配对胜率（A-A 双跑 + v6 48% 对齐）。
    关键：评估侧地主必须 argmax 出牌（不能走 MCAgent 训练采样 tau 路径），
    否则“随机出牌对规则”≈ 3.5% 的假低位（冒烟已踩）。"""
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    import copy as _c
    qnet.eval()
    wins = []
    for pair in range(pairs):
        rng = random.Random(seed * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            wins.append(0)
            continue
        g = _c.deepcopy(g0)
        bs = g.rng.random()
        base = RuleAI(rng=random.Random(int(bs * 10**9)))
        # 评估地主 = 当前策略 argmax（AnchorStrat kind='gen' 用 qnet argmax）
        agent = AnchorStrat(qnet, tok, vocab, 'gen', dev)
        agent.opp = base
        class EvalStrat:
            def __init__(self, ag, op):
                self.ag = ag
                self.op = op
            def __getattr__(self, name):
                return getattr(self.op, name)
            def use_phase_action(self, game, p):
                if p.identity == 'zhu':
                    return self.ag.use_phase_action(game, p)
                return self.op.use_phase_action(game, p)
        g.strat = EvalStrat(agent, base)
        g.recorder = None
        try:
            g.phaseLoop(start=g.zhu, max_rounds=100)
            wins.append(1 if g.winner == 'zhu' else 0)
        except Exception:
            wins.append(0)
    # A/A 必须在 eval 态跑（qnet.train() 会开 dropout=0.1 → 两次前向 argmax 抖 → 假不一致）。
    # 实测 train 态 27/40、eval 态 40/40（2026-11-08 定位）。
    qnet.eval()
    aa_ok = 0
    for pair in range(min(40, pairs)):
        rng = random.Random(seed * 10000 + pair)
        base0 = RuleAI(rng=rng)
        g0 = DoudizhuGame(rng=rng, strat=base0, mode='normal')
        try:
            g0.setup()
        except Exception:
            continue
        outs = []
        for _ in range(2):
            g = _c.deepcopy(g0)
            bs = g.rng.random()
            base = RuleAI(rng=random.Random(int(bs * 10**9)))
            ag = AnchorStrat(qnet, tok, vocab, 'gen', dev)
            ag.opp = base
            class ES2:
                def __init__(self, ag2, op2):
                    self.ag2 = ag2; self.op2 = op2
                def __getattr__(self, name):
                    return getattr(self.op2, name)
                def use_phase_action(self, game, p):
                    if p.identity == 'zhu':
                        return self.ag2.use_phase_action(game, p)
                    return self.op2.use_phase_action(game, p)
            g.strat = ES2(ag, base)
            g.recorder = None
            try:
                g.phaseLoop(start=g.zhu, max_rounds=100)
                outs.append((g.winner, g.roundNumber))
            except Exception:
                outs.append(('err', -1))
        if outs[0] == outs[1]:
            aa_ok += 1
    print(f"  A/A 双跑一致率: {100*aa_ok/max(1,min(40,pairs)):.0f}% "
          f"({aa_ok}/{min(40,pairs)})", flush=True)
    # 不再恢复 train()：训练全程恒 eval（dropout 关不阻 backward），
    # 保证采集/重前向/评估三者 dropout mask 一致（gen1 爆炸即 train 态恢复所致）
    return {'wr': 100.0 * sum(wins) / max(1, len(wins)), 'wins': wins}


if __name__ == '__main__':
    main()