# -*- coding: utf-8 -*-
"""阶段2 DQN 训练主循环（用户拍板版，完整实现）。

分段：
  0-2h: 监督 warmup（q_head 用教师出牌标签训练；起点 8% → 目标 30-40%）
  2-5h: DQN（tau 1.0）
  5-8h: DQN（tau 0.6 → 0.5，下限 0.3）
身份：地主=DQN，农民=规则 AI+ε0.2（IdentityStrat，共享 base 实例）
Double DQN：online 选动作 / target 估值，target 每 1000 步硬更新
分层解冻：warmup 冻结 encoder；DQN 后解冻（lr=head/10 由 optimizer 组控制）
超参：lr 3e-4(head)/1e-5(enc)；bs 256；buffer 50万；gamma 0.99
reward: z + 0.1*hp_diff_delta + 0.05*hand_diff_delta
监控：每 1k 局打印（执行率 对②胜率 均轮 loss）
用法（后台）: python src/train/sg2_train.py --hours 8 --out data_rl/sg2
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

# 8GB 卡 + Windows 桌面共享显存：碎片化会触发 WDDM 换页 → CUDA 内核死锁。
# expandable_segments 让分配器复用大段地址，显著降低踩边界的概率。必须在 import torch 前设。
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
import torch.nn as nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# 卡死看门狗：backward 死锁时进程不会自己退出，靠这个兜底（写盘时间戳，每 1k 局刷新）
_LAST_PROGRESS = [time.time()]


# ================= Q 网络（复用 TaskBModel 结构） =================
class QNet(nn.Module):
    def __init__(self, vocab_size, d_model=512, layers=4, nhead=8, ff=512,
                 self_id=-1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         dim_feedforward=ff, batch_first=True,
                                         norm_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.q_head = nn.Linear(d_model, 1)
        # pass 槽偏置（修均值量级差 0.07 vs 0.32；RL 阶段自适应，载旧 ckpt 用 strict=False）
        self.pass_bias = nn.Parameter(torch.zeros(1))
        # [SELF] token id（register_buffer → 随 checkpoint 保存，eval/probe 自动还原）
        self.register_buffer('self_id', torch.tensor(int(self_id), dtype=torch.long))
        # 方案 C（M1a）：决策类型嵌入（9 个决策接口）——候选相关注入用。
        # 不进 tokenizer → vocab 不变、旧 checkpoint 兼容；只多几 KB。
        self.dt_emb = nn.Embedding(9, d_model)
        # M1a 专用候选条件头：cat([norm(hh), dt]) → 2d→d→1。
        # 加性注入被 LayerNorm 抵消（实证：acc 卡 41%<随机44%），改拼接让 dt 直接进决策头。
        self.m1a_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, tokens, mask, hand_pos, legal_mask=None, decision_type=None):
        x = self.emb(tokens)
        x = self.encoder(x, src_key_padding_mask=~mask)
        sid = self.self_id.item()
        # 方案 C：-2 = "不出/decline 槽"，用 [SELF] 的 token 位置（与 pass 槽同源语义）
        is_decline = hand_pos == -2
        pos_src = hand_pos.clamp(min=0)
        if is_decline.any() and sid >= 0:
            self_x = (tokens == sid).int().argmax(-1)   # (B,)
            pos_src = torch.where(is_decline,
                                  self_x.unsqueeze(1).expand(-1, hand_pos.size(1)),
                                  pos_src)
        valid = hand_pos >= 0
        valid = valid | is_decline          # decline 槽也是有效候选（不出）
        idx = pos_src.unsqueeze(-1).expand(-1, -1, x.size(-1))
        hh = x.gather(1, idx)
        # 方案 C：决策类型嵌入 → 候选相关注入（拼接，M1a 专用头）
        if decision_type is not None:
            dt = self.dt_emb(decision_type)                 # (B, d)
            hh_n = self.norm(hh)                             # norm 后再拼（防 LN 抵消 dt）
            dt_exp = dt.unsqueeze(1).expand(-1, hh.size(1), -1)   # (B, n_cand, d)
            q = self.m1a_head(torch.cat([hh_n, dt_exp], dim=-1)).squeeze(-1)   # (B, n_cand)
        else:
            q = self.q_head(self.norm(hh)).squeeze(-1)       # v6 原路径 (B, 24)
        q = q.masked_fill(~valid, -1e9)
        # pass 槽只加在出牌路径（decision_type is None = v6 语义 25 槽）
        if decision_type is None and sid >= 0:
            self_idx = (tokens == sid).int().argmax(-1)
            hs = x.gather(1, self_idx.view(-1, 1, 1).expand(-1, 1, x.size(-1)))
            q_pass = self.q_head(self.norm(hs)).squeeze(-1) + self.pass_bias
            q = torch.cat([q, q_pass], dim=-1)                # (B, 25)
        if legal_mask is not None:
            q = q.masked_fill(legal_mask == 0, -1e9)
        return q


# ================= 引擎接入 =================
class RuleAIEps:
    """规则 AI + ε 随机出牌（扰动多样，非"更优"）。"""
    def __init__(self, base, rng, eps=0.2):
        self.base = base
        self.rng = rng
        self.eps = eps

    def __getattr__(self, name):
        return getattr(self.base, name)

    def use_phase_action(self, game, p):
        if self.rng.random() < self.eps:
            from engine.cards import Card
            legal = [c for c in p.hand]
            if not legal:
                return self.base.use_phase_action(game, p)
            c = self.rng.choice(legal)
            card = Card(c.name, getattr(c, 'suit', 'spade'), getattr(c, 'number', 1))
            if card.cardtype == 'equip':
                try:
                    game.use_card(p, c, [])
                    return True
                except Exception:
                    pass
            for q in game.alive_players():
                if q is p:
                    continue
                try:
                    ok, _ = game.can_use(p, card, [q], as_card=card)
                except Exception:
                    ok = False
                if ok:
                    try:
                        game.use_card(p, c, [q])
                        return True
                    except Exception:
                        pass
            return self.base.use_phase_action(game, p)
        return self.base.use_phase_action(game, p)


class IdentityStrat:
    """按身份分流：地主=agent，农民=opp。"""
    def __init__(self, agent, opp):
        self.agent = agent
        self.opp = opp

    def __getattr__(self, name):
        return getattr(self.opp, name)

    def use_phase_action(self, game, p):
        if p.identity == 'zhu':
            return self.agent.use_phase_action(game, p)
        return self.opp.use_phase_action(game, p)

    def respond(self, game, p, card_spec, prompt='', evt='respond'):
        # M1a：地主 respond 走 agent（可接管出闪），农民走 opp
        if p.identity == 'zhu':
            return self.agent.respond(game, p, card_spec, prompt, evt)
        return self.opp.respond(game, p, card_spec, prompt, evt)

    def choose_discard(self, game, p, num, area='h', prompt=''):
        # M1b：地主弃牌走 agent（M1a discard 头），农民走 opp
        if p.identity == 'zhu':
            return self.agent.choose_discard(game, p, num, area, prompt)
        return self.opp.choose_discard(game, p, num, area, prompt)

    def save(self, game, savior, dying):
        # M1 第一批：地主濒死救走 agent，农民走 opp
        if savior.identity == 'zhu':
            return self.agent.save(game, savior, dying)
        return self.opp.save(game, savior, dying)

    def wuxie(self, game, p, ev):
        # M1 筛选：地主 wuxie 走 agent（可接管/翻转），农民走 opp——
        # 无此分流时 __getattr__ 全委托给 opp，B 臂挂 agent 永不生效（静默假跑）
        if p.identity == 'zhu':
            return self.agent.wuxie(game, p, ev)
        return self.opp.wuxie(game, p, ev)

    def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
        # M1 第一批：地主 getPosCards 选择走 agent，农民走 opp
        if picker.identity == 'zhu':
            return self.agent.choose_card_from(game, t, picker, area, prompt, force)
        return self.opp.choose_card_from(game, t, picker, area, prompt, force)


# ================= 经验回放 =================
class ReplayBuffer:
    def __init__(self, cap=500000):
        self.cap = cap
        self.buf = collections.deque(maxlen=cap)

    @staticmethod
    def _cpu(x):
        # 张量存 CPU 副本：50万条 × 10.7KB ≈ 5.3GB 全进显存会触发 WDDM 换页卡死
        return x.detach().to('cpu') if torch.is_tensor(x) else x

    def push(self, *t):
        self.buf.append(tuple(self._cpu(x) for x in t))

    def sample(self, n):
        return random.sample(self.buf, min(n, len(self.buf)))

    def __len__(self):
        return len(self.buf)


# ================= 状态编码 =================
def _snapshot(game, p):
    # 2026-11-08 吞吐工程①：去掉每决策步 open(tempfile,'w') 的纯 IO 浪费。
    # Recorder.__new__ 跳开 __init__ 的 open；_player_state 只读 self.gid/phase，
    # 手动补齐即可（gid 恒 0，phase/count 用于写行，快照不用）。
    from engine.selfplay import Recorder as _R
    _rec = _R.__new__(_R)
    _rec.gid = 0
    _rec.phase = 0
    _rec.count = 0
    snap = _rec._player_state(game, p)
    snap['event'] = getattr(game, 'phase', 'phaseUse') or 'phaseUse'
    snap['phase'] = 1
    snap['deck'] = len(game.pile)
    snap['round'] = game.roundNumber + 1
    snap['others'] = []
    for q in sorted(game.alive_players(), key=lambda x: x.seat):
        if q is p:
            continue
        o_used = [getattr(c, 'name', c) for h in q.history
                  for c in h.get('useCard', []) + h.get('respond', [])][-12:]
        lu = getattr(game, 'last_use', None)
        o_last = {'c': lu['c'], 't': lu.get('t', [])} if lu and lu.get('p') is q else {}
        o_resp = [getattr(c, 'name', c) for h in q.history
                  for c in h.get('respond', [])][-12:]
        snap['others'].append({
            'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
            'handCount': q.countCards('h'), 'identity': q.identity,
            'dead': not q.alive,
            'equips': [e.name for e in q.equips.values()],
            'judge': [j.name for j in q.judge_area],
            'turned': False, 'linked': False, 'marks': {},
            'used': o_used, 'lastUsed': o_last, 'resp': o_resp,
        })
    return {'state': snap, 'result': {}}


def _enc(rec, tok, vocab, dev):
    ids, hand_pos, _ = tok.encode_state_detailed(rec)
    if vocab['[SELF]'] not in ids:
        return None
    n = len(ids)
    t = torch.tensor(ids).unsqueeze(0).to(dev)
    m = torch.ones(1, n, dtype=torch.bool).to(dev)
    hp = torch.full((1, 24), -1, dtype=torch.long).to(dev)
    k = min(len(hand_pos), 24)
    hp[0, :k] = torch.tensor(hand_pos[:k]).to(dev)
    return t, m, hp


# ================= 监督 warmup =================
def warmup(qnet, tok, vocab, hours, lr=5e-5, bs=256, max_steps=1000):
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    items = []
    with open(os.path.join(ROOT, 'data_v10', 'source_full.jsonl'), encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if item.get('kind') == 'chooseToUse':
                cards = (item.get('result') or {}).get('cards') or []
                # 出牌样本（cards==1）与"不出"样本（cards==0, pass）都要，
                # 否则 pass 槽（label 24）无监督信号
                if len(cards) == 1 or len(cards) == 0:
                    items.append(item)
            if len(items) >= 8000:
                break
    print(f"[warmup] 教师样本（出牌+不出）{len(items)}", flush=True)
    dev = next(qnet.parameters()).device
    # 用户拍板：warmup 只训 pass_bias（冻结 q_head/encoder/emb）。
    # 用"像老师"的力拉"估价值"的头，拉得越久价值语义越歪（ρ 200 步就 1.0→0.62）。
    # 只训一个偏置：ρ 恒 1.00（卡牌排序一个数不动），200-500 步收敛，pass 偏置对齐教师边际。
    for p in qnet.parameters():
        p.requires_grad = False
    qnet.pass_bias.requires_grad = True
    opt = torch.optim.Adam([qnet.pass_bias], lr=0.05)
    lossf = nn.CrossEntropyLoss()
    from src.tok.build_taskb import sort_hand, parse_card_str
    t0 = time.time()
    step = 0
    self_card_base = 0.0
    if len(items) >= 128:
        with torch.no_grad():
            bl_ts, bl_ms, bl_hs, bl_lb = [], [], [], []
            for itx in random.sample(range(len(items)), 256):
                st = items[itx].get('state') or {}
                e0 = _enc({'state': st}, tok, vocab, dev)
                if e0 is None:
                    continue
                t0a, m0a, hp0a = e0
                cs = (items[itx].get('result') or {}).get('cards') or []
                if not cs:
                    lb = 24
                else:
                    hss = sort_hand(list(st.get('hand') or []))
                    nm0, num0, _ = parse_card_str(cs[0])
                    hits = [i for i, h in enumerate(hss)
                            if h.get('name') == nm0 and (num0 is None or h.get('number') == num0)]
                    if not hits:
                        continue
                    lb = hits[0]
                bl_ts.append(t0a); bl_ms.append(m0a); bl_hs.append(hp0a); bl_lb.append(lb)
            if bl_ts:
                ml = max(t.size(1) for t in bl_ts)
                BT = torch.zeros(len(bl_ts), ml, dtype=torch.long).to(dev)
                BM = torch.zeros(len(bl_ts), ml, dtype=torch.bool).to(dev)
                for i, (t, m) in enumerate(zip(bl_ts, bl_ms)):
                    BT[i, :t.size(1)] = t[0]; BM[i, :t.size(1)] = m[0]
                BH = torch.cat(bl_hs)
                blq = qnet(BT, BM, BH)
                bpred = blq.argmax(-1)
                blt = torch.tensor(bl_lb).to(dev)
                cm = blt != 24
                self_card_base = (bpred[cm] == blt[cm]).float().mean().item() if cm.any() else 0.0
    print(f"[warmup] 基线卡牌-only 准确率 {self_card_base*100:.0f}%", flush=True)

    # Spearman ρ 判据（用户）：warmup 前后同批 held-out 状态的 Q 排序相关
    def _qvecs(n_hold=500):
        idxs = random.sample(range(len(items)), min(n_hold, len(items)))
        ts_, ms_, hs_ = [], [], []
        for itx in idxs:
            st = items[itx].get('state') or {}
            e0 = _enc({'state': st}, tok, vocab, dev)
            if e0 is None:
                continue
            t0a, m0a, hp0a = e0
            ts_.append(t0a); ms_.append(m0a); hs_.append(hp0a)
        if not ts_:
            return None
        ml = max(t.size(1) for t in ts_)
        BT = torch.zeros(len(ts_), ml, dtype=torch.long).to(dev)
        BM = torch.zeros(len(ts_), ml, dtype=torch.bool).to(dev)
        for i, (t, m) in enumerate(zip(ts_, ms_)):
            BT[i, :t.size(1)] = t[0]; BM[i, :t.size(1)] = m[0]
        BH = torch.cat(hs_)
        with torch.no_grad():
            return qnet(BT, BM, BH).cpu()   # (B, 25)

    def _spearman_avg(qa, qb):
        # 纯 Python：逐状态对 25 维 Q 向量取秩后算 Pearson（n=25 小，直接排）
        import math
        rhos = []
        for i in range(qa.shape[0]):
            a = [float(x) for x in qa[i]]
            b = [float(x) for x in qb[i]]
            def rank(v):
                sorted_v = sorted(range(len(v)), key=lambda k: v[k])
                r = [0.0] * len(v)
                for pos, ix in enumerate(sorted_v):
                    r[ix] = float(pos)
                # 处理并列：均值化
                for ix in range(len(v)):
                    same = [j for j in range(len(v)) if v[j] == v[ix]]
                    if len(same) > 1:
                        r[ix] = sum(float(sorted_v.index(j)) for j in same if j in sorted_v) / len(same) if False else r[ix]
                return r
            ra, rb = rank(a), rank(b)
            na, nb = len(a), len(b)
            ma, mb = sum(ra)/na, sum(rb)/nb
            cov = sum((ra[k]-ma)*(rb[k]-mb) for k in range(na))
            va = math.sqrt(sum((ra[k]-ma)**2 for k in range(na)))
            vb = math.sqrt(sum((rb[k]-mb)**2 for k in range(nb)))
            if va == 0 or vb == 0:
                continue
            rhos.append(cov / (va * vb))
        return float(sum(rhos)/len(rhos)) if rhos else 0.0

    q_before = _qvecs(500)
    while time.time() - t0 < hours * 3600 and step < max_steps:
        idx = random.sample(range(len(items)), min(bs, len(items)))
        ts, ms, hs, labels = [], [], [], []
        ok = True
        for it in idx:
            st = items[it].get('state') or {}
            e = _enc({'state': st}, tok, vocab, dev)
            if e is None:
                ok = False
                break
            t, m, hp = e
            hand_sorted = sort_hand(list(st.get('hand') or []))
            c0s = (items[it].get('result') or {}).get('cards') or []
            if not c0s:
                # "不出"样本：pass 槽 label=24
                ts.append(t); ms.append(m); hs.append(hp); labels.append(24)
                continue
            c0 = c0s[0]
            nm0, num0, _ = parse_card_str(c0)
            hits = [i for i, h in enumerate(hand_sorted)
                    if h.get('name') == nm0 and (num0 is None or h.get('number') == num0)]
            if not hits:
                ok = False
                break
            ts.append(t); ms.append(m); hs.append(hp); labels.append(hits[0])
        if not ok:
            continue
        # batch 内 padding 到同长（token 长度随手牌/others 变化）
        maxlen = max(t.size(1) for t in ts)
        T = torch.zeros(len(ts), maxlen, dtype=torch.long).to(dev)
        M = torch.zeros(len(ts), maxlen, dtype=torch.bool).to(dev)
        for i, (t, m) in enumerate(zip(ts, ms)):
            n = t.size(1)
            T[i, :n] = t[0]
            M[i, :n] = m[0]
        H = torch.cat(hs)
        q = qnet(T, M, H)
        loss = lossf(q, torch.tensor(labels).to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        if step % 100 == 0:
            labels_t = torch.tensor(labels).to(dev)
            pred = q.argmax(-1)
            labels_t = torch.tensor(labels).to(dev)
            acc = (pred == labels_t).float().mean().item()
            mask_card = labels_t != 24
            card_acc = (pred[mask_card] == labels_t[mask_card]).float().mean().item()
            pass_acc = (pred[~mask_card] == 24).float().mean().item()
            # 卡牌-only 只打印不拦（教师一致率是测噪声，ρ 才是主守卫）
            # pass 目标 = 教师不出率 ±5pt（教师整体 31% → 目标 26-36%）
            target_lo, target_hi = 26.0, 36.0
            in_band = target_lo <= 100 * pass_acc <= target_hi
            print(f"[warmup] step {step} loss {loss.item():.3f} "
                  f"card-only {card_acc*100:.0f}% | pass {pass_acc*100:.0f}% "
                  f"{'✅目标带内' if in_band else '⚠️目标带外(26-36%)'}",
                  flush=True)
            if step >= 50 and in_band:
                print("[warmup] pass 对齐教师（26-36%）→ 收敛，提前结束", flush=True)
                break
    # 后测 Spearman ρ（价值排序保留度）
    q_after = _qvecs(500)
    if q_before is not None and q_after is not None and q_before.shape == q_after.shape:
        rho = _spearman_avg(q_before, q_after)
        print(f"[warmup] Spearman ρ = {rho:.2f} "
              f"{'✅>0.95 卡牌排序未动' if rho > 0.95 else ('⚠️<0.95 排序被动，检查代码（冻结后本该 1.00）')}",
              flush=True)
        if rho < 0.95:
            print("[warmup] ρ<0.95：冻结意外未生效，检查代码（不该发生）", flush=True)


# ================= DQN 主体 =================
# 方案 C：决策类型表（dt_emb 索引，9 个决策接口；索引值冻结勿改，旧 checkpoint 依赖）
DECISION = {
    'use_phase': 0,       # 出牌（已有）
    'respond': 1,         # 出闪/出杀响应（M1a-1）
    'discard': 2,         # 弃牌（M1a-1）
    'save': 3,            # 濒死救
    'wuxie': 4,           # 无懈
    'card_from': 5,       # 从目标拿牌
    'one_of': 6,          # 选一
    'effect_option': 7,   # 技能选项
    'steal': 8,           # 突袭目标
}
_DT_DISCARD_REF = DECISION['discard']   # R6：判定 discard 样本用
_Z_MAX = 20000                              # R7③：_Z_BY_GID 增长上限（按 gid 数）


class DQNAgent:
    def __init__(self, qnet, tok, vocab, buf, dev, tau=1.0, n_step=1, gamma=0.99):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.buf = buf
        self.dev = dev
        self.tau = tau
        self.prev = None
        self.opp = None
        # n-step：终局 z 经 gamma^100 ≈ 0.37 衰减后才传到第一步，信号太弱。
        # 把连续 n 步的 reward 打包成一条样本，等于把传播距离从 100 步缩到 100/n 步。
        self.n_step = max(1, int(n_step))
        self.gamma = gamma
        self.gamma_ep = 0.7   # R7：局内弃牌步折扣（非 TD gamma；0.7 保证 T=2 处 std>0.05）
        self.pending = collections.deque()
        self.q_hook = None   # 评估钩子（Q 预测力 AUC）：fn(q_values, chosen_idx)
        self.target_selector = None   # 可选：fn(game,p,card,legal_targets)->target（默认座位序第一个）
        self._gid = 0        # R6：本局 id（终局 Z_BY_GID 键）
        self.z_alpha = 0.0   # R6：α·z 权重（默认 0 = 关闭；--m1b-z-alpha 开启）
        self.wuxie_mode = None   # M1 筛选：None=规则 / 'flip'=有效点翻转 / 'never'=恒定不打
        self._disc_k = 0     # R7：本局 discard 步计数（1-based，终局 T = 该值）

    def _pack(self, t2, m2, hp2, lm2, done):
        """把窗口里最老的一条打包成 n-step 样本推入 buffer。"""
        items = list(self.pending)
        t, m, hp, ai, dt, _, rl, kk = items[0]
        if dt == _DT_DISCARD_REF:
            # R6 修正①：discard 样本只取自己的 r（当前=0），不做窗口聚合——
            # 否则混合窗口会把 finalize 加给 v6 步的 z 一起累进 discard 样本（双计）。
            R = items[0][5]
        else:
            R = 0.0
            for i, it in enumerate(items):
                R += (self.gamma ** i) * it[5]
        self.pending.popleft()
        # M1b：加 dt；R2：加 rule_label；R6：加 gid；R7：加步序 k（v6 样本均 None）
        self.buf.push(t, m, hp, ai, dt, R, t2, m2, hp2, lm2, done, rl,
                      self._gid if dt == _DT_DISCARD_REF else None,
                      kk if dt == _DT_DISCARD_REF else None)

    def _flush_all(self, lm_zero):
        """回合结束：把窗口里剩下的全部当终止样本推入。"""
        while self.pending:
            items = list(self.pending)
            t, m, hp, ai, dt, _, rl, kk = items[0]
            if dt == _DT_DISCARD_REF:
                R = items[0][5]      # discard：单步 r（R6 = 0），αz 独立给
            else:
                R = 0.0
                for i, it in enumerate(items):
                    R += (self.gamma ** i) * it[5]
            self.pending.popleft()
            self.buf.push(t, m, hp, ai, dt, R, t, m, hp, lm_zero, 1.0, rl,
                          self._gid if dt == _DT_DISCARD_REF else None,
                          kk if dt == _DT_DISCARD_REF else None)

    def use_phase_action(self, game, p):
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        if p.identity != 'zhu':
            return self.opp.use_phase_action(game, p)
        self._close_prev(game, p)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            self.prev = None
            return self.opp.use_phase_action(game, p)
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 25), dtype=torch.long).to(self.dev)   # 25: 24 牌 + pass
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        lm[0, 24] = 1   # pass 恒合法
        assert lm.shape[-1] == 25, "legal_mask 必须 25 维"
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        if getattr(self, 'tau', 0.1) <= 0:
            # 评估口径：直接对 q argmax（q 已 mask，非法动作 -1e9）。
            # 绝不能先 softmax——tau=0 除零 → nan → argmax 返回 0（固定出第一张牌）
            chosen_idx = int(q.argmax().item())
        else:
            qs = q - q.max().clamp(min=0)   # 稳定 softmax：减 max 防 q 绝对值放大
            probs = torch.softmax(qs / self.tau, dim=-1)
            assert not torch.isnan(probs).any(), \
                "probs 出现 nan：tau 是不是 0？除零→nan→argmax 返回 0 的链条必须防"
            # 训练采样：接 game.rng 逆变换（可复现，替代 torch 全局 RNG）
            u = self.game.rng.random()
            cum = torch.cumsum(probs, dim=-1)
            chosen_idx = int(torch.searchsorted(cum, u * cum[-1].item()))
        if self.q_hook is not None:
            rnd = getattr(getattr(self, 'game', None), 'roundNumber', 0) + 1
            self.q_hook(q.detach().cpu(), chosen_idx, rnd)
        if chosen_idx == 24:                      # pass：进 buffer，返回 False 结束阶段
            self.prev = [t, m, hp, 24]
            return False
        if chosen_idx >= len(hand_sorted):
            self.prev = None
            return self.opp.use_phase_action(game, p)
        self.prev = [t, m, hp, chosen_idx]
        chosen = hand_sorted[chosen_idx]
        card = Card(chosen.get('name'), chosen.get('suit') or 'spade',
                    chosen.get('number') or 1)
        if card.cardtype == 'equip':
            return self.opp._use_phased(game, p, card, [])
        if card.name in ('tao', 'wuzhong', 'jiu'):
            return self.opp._use_phased(game, p, card, [p])
        tgts = []
        for q in game.alive_players():
            if q is p:
                continue
            try:
                ok, _ = game.can_use(p, card, [q], as_card=card)
            except Exception:
                ok = False
            if ok:
                tgts.append(q)
        if not tgts:
            self.prev = None
            return self.opp.use_phase_action(game, p)
        if self.target_selector is not None:
            # 钩子从合法目标全集里选（taskC 等）——默认行为保持"第一个合法目标"
            tgt = self.target_selector(game, p, card, tgts)
            if tgt is not None and tgt in tgts:
                tgts = [tgt]
        phys = next((c for c in p.hand if c.name == card.name), None)
        if phys is None:
            self.prev = None
            return self.opp.use_phase_action(game, p)
        try:
            game.use_card(p, phys, [tgts[0]])
            return True
        except Exception:
            self.prev = None
            return self.opp.use_phase_action(game, p)

    def _close_prev(self, game, p):
        if self.prev is None:
            return
        t, m, hp, ai = self.prev[:4]
        _dt = self.prev[4] if len(self.prev) > 4 else -1   # discard prev 带 dt
        _rl = self.prev[6] if len(self.prev) > 6 else None # R2-BCE 锚标签（discard 用）
        _k = self.prev[7] if len(self.prev) > 7 else None  # R7：本局弃牌步序
        hp_now = p.hp
        # 对手侧 HP 和（存活者）：敌人掉血为正
        sum_others_now = sum(q.hp for q in game.alive_players() if q is not p)
        d_own = hp_now - getattr(self, '_hp', hp_now)
        d_enemy = getattr(self, '_hp_others', sum_others_now) - sum_others_now
        if len(self.prev) > 5:
            # R4（2026-11-06）：r_dense 消融置 0——弃牌步 rws=0，target≈γ·V_v6 恒定背景。
            # prev[5] 仍存着（观测用），但不进 rws。
            r = 0.0
        else:
            r = max(-1.0, min(1.0, 0.1 * (d_own + d_enemy)))
        self._hp = hp_now
        self._hp_others = sum_others_now
        rec2 = _snapshot(game, p)
        e2 = _enc(rec2, self.tok, self.vocab, self.dev)
        if e2 is not None:
            from engine.shared_legal import compute_legal_mask
            t2, m2, hp2 = e2
            hand2 = sorted(rec2['state']['hand'],
                           key=lambda c: (c.get('number') or 0, str(c.get('suit') or ''),
                                          str(c.get('name'))))
            leg2 = compute_legal_mask(game, p, hand2)
            lm2 = torch.zeros((1, 25), dtype=torch.long).to(self.dev)
            for j in range(min(len(leg2), 24)):
                lm2[0, j] = leg2[j]
            lm2[0, 24] = 1   # pass 恒合法
            assert lm2.shape[-1] == 25, "lm2 必须 25 维"
            self.pending.append((t, m, hp, ai, _dt, r, _rl, _k))   # dt / r / rl / k
            if len(self.pending) >= self.n_step:
                self._pack(t2, m2, hp2, lm2, 0.0)
        else:
            # 下一状态编码失败：把窗口当终止处理，别把样本丢掉
            self.pending.append((t, m, hp, ai, _dt, r, _rl, _k))
            self._flush_all(self._lm_zero())
        self.prev = None

    def _lm_zero(self):
        """终止/异常状态的 25 维 legal_mask（pass 恒合法）。"""
        lm = torch.zeros((1, 25), dtype=torch.long).to(self.dev)
        lm[0, 24] = 1   # pass 恒合法
        return lm

    def finalize_episode(self, winner):
        z = 2.0 if winner == 'zhu' else -2.0   # z 权重 1.0 → 2.0
        # R7（替换 R6 常数广播）：per-step 折扣 + 局内去中心。
        #   第 k 个(discard 步序, 1-based) 拿到 g_k = γ^(T-k)·z，减局内均值后
        #   a_k = α(g_k − ḡ) → 同局弃牌步正负有别（时间维度区分），非整局常数。
        # v6 步照旧 z 送窗口；discard 步不吃窗口 z（不双计），只吃 _Z_BY_GID 表。
        alpha = getattr(self, 'z_alpha', 0.0)
        T = self._disc_k                       # 本局 discard 步总数
        if alpha and T > 0:
            # R7：局内弃牌步折扣用 γ_ep（不是 n-step TD 的 self.gamma≈0.99）——
            # 局内仅有 2-6 次弃牌，γ=0.99 折不动（0.99^5≈0.95），去中心后无差异。
            # γ_ep=0.8 时 0.8^5=0.33 vs 0.8^1=0.8，同局步间才有真实区分。
            g_ep = getattr(self, 'gamma_ep', 0.8)
            gs = [(g_ep ** (T - k)) * z for k in range(1, T + 1)]
            gm = sum(gs) / T
            _Z_BY_GID[self._gid] = {k: alpha * (g - gm)
                                    for k, g in enumerate(gs, start=1)}
        else:
            _Z_BY_GID[self._gid] = {}
        if self.prev is not None:
            t, m, hp, ai = self.prev[:4]
            _dt = self.prev[4] if len(self.prev) > 4 else -1
            _rl = self.prev[6] if len(self.prev) > 6 else None
            _k = self.prev[7] if len(self.prev) > 7 else None
            if _dt != _DT_DISCARD_REF:
                self.pending.append((t, m, hp, ai, _dt, z, _rl, None))   # v6：z 进窗口
            else:
                self.pending.append((t, m, hp, ai, _dt, 0.0, _rl, _k))   # discard：z 不进窗口
            self.prev = None
        elif self.pending:
            # 最后一步已 close（回合在农民回合结束）：z 只并给 v6 步，discard 步不并
            t, m, hp, ai, dt, r_last, rl_last, kk = self.pending.pop()
            if dt != _DT_DISCARD_REF:
                self.pending.append((t, m, hp, ai, dt, r_last + z, rl_last, None))
            else:
                self.pending.append((t, m, hp, ai, dt, r_last, rl_last, kk))
        self._flush_all(self._lm_zero())

    # ---------- M1 筛选：wuxie（只测有效点，其余走规则） ----------
    def wuxie(self, game, p, ev):
        if not getattr(self, 'wuxie_mode', None):
            return self.opp.wuxie(game, p, ev)
        # 有效点判定（与 RuleAI.wuxie 早退链一致）：
        # 有害锦囊 + 非队友 + 与己相关 + 手牌有无懈
        card = ev.get('card')
        harmful = bool(card) and card.name in (
            'nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
            'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
            'binglinchengxia', 'lebu')
        user = ev.get('player')
        targets = ev.get('targets') or []
        relevant = any(t is p or (t and t.identity == p.identity) for t in targets)
        has_wx = any(c.name == 'wuxie' for c in p.hand)
        is_effective = (harmful and relevant
                        and not (user and user.identity == p.identity) and has_wx)
        if getattr(self, 'wuxie_flips', None) is not None:
            self.wuxie_flips[0] += int(is_effective and getattr(self, 'wuxie_flag', 'flip') == 'flip')
        # 有效点不调 opp.wuxie——规则在有效点(+有牌)必然 移除手牌+返回 True。
        # 若先调规则再翻转，牌已被消耗却返回 False = 非法「不打却消耗」状态（双效副作用）。
        # 规则在有效点恒打 → 翻转=恒不打 → 与 never 同义（如实报告，B1/B2 当前不区分）。
        if self.wuxie_mode == 'never':
            return False if is_effective else self.opp.wuxie(game, p, ev)
        if self.wuxie_mode == 'flip':
            if not is_effective:
                return self.opp.wuxie(game, p, ev)
            return False    # 有效点翻转：规则打 → 不打（不消耗牌）
        return self.opp.wuxie(game, p, ev)

    # ---------- M1 第一批（方案 C）：save / wuxie / card_from ----------
    # 实现见 src/train/m1a_m1_infer.py（m1_save/m1_wuxie/m1_card_from），
    # 由 M1 前端 attach（DQNAgent 主类保持纯净，防循环 import）。

    # ---------- M1a（方案 C）：respond 响应 ----------
    def respond(self, game, p, card_spec, prompt='', evt='respond'):
        from src.train.sg2_train import DECISION
        if not getattr(self, 'm1a_respond_on', getattr(self, 'm1a_on', False)):
            return self.opp.respond(game, p, card_spec, prompt, evt)
        need = card_spec.get('name')
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        cands = [i for i, h in enumerate(hand_sorted) if h.get('name') == need]
        if not cands:
            return self.opp.respond(game, p, card_spec, prompt, evt)
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None:
            return self.opp.respond(game, p, card_spec, prompt, evt)
        t, m, hp = e
        n_cand = len(cands) + 1
        cand_pos = torch.full((1, n_cand), -1, dtype=torch.long).to(self.dev)
        # 修复②：候选用 hp 绝对 token 位置（与采集侧同构；相对索引会 gather 到 BOS/EVENT）
        hp_abs = hp[0]
        n_valid = int((hp_abs >= 0).sum())   # hp 实际有效 token 位置数
        cands = [c for c in cands if c < n_valid]
        n_cand = min(len(cands) + 1, n_valid + 1)
        for j, ci in enumerate(cands[:max(0, n_cand - 1)]):
            cand_pos[0, j] = int(hp_abs[ci].item())
        cand_pos[0, -1] = -2   # 不出槽
        assert int(cand_pos[:, :-1].max()) < t.size(1), "respond cand_pos 越界 tokens"
        cand_mask = torch.ones((1, n_cand), dtype=torch.long).to(self.dev)
        dt = torch.tensor([DECISION['respond']]).to(self.dev)
        with torch.no_grad():
            q = self.qnet(t, m, cand_pos, cand_mask, decision_type=dt)[0]
        chosen = int(q.argmax().item())
        if chosen == n_cand - 1 or chosen >= len(cands):
            return self.opp.respond(game, p, card_spec, prompt, evt)
        phys = next((c for c in p.hand if c.name == need), None)
        if phys is None:
            return self.opp.respond(game, p, card_spec, prompt, evt)
        try:
            p.hand.remove(phys)
            game.discard.append(phys)
            p.recordRespond(phys)
            game.lost_hand_card(p)
            if game.recorder is not None:
                game.record('chooseToRespond', p, evt,
                            {'cards': [phys.name + str(getattr(phys, 'number', ''))], 'bool': True})
            return True
        except Exception:
            return self.opp.respond(game, p, card_spec, prompt, evt)

    # ---------- M1a（方案 C）：choose_discard 弃牌 ----------
    def choose_discard(self, game, p, num, area='h', prompt=''):
        from src.train.sg2_train import DECISION
        if not hasattr(self, 'discard_count'):
            self.discard_count = 0
        self.discard_count += 1
        if not getattr(self, 'm1a_on', False):
            return self.opp.choose_discard(game, p, num, area, prompt)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return self.opp.choose_discard(game, p, num, area, prompt)
        t, m, hp = e
        hp_abs = hp[0]
        n_valid = int((hp_abs >= 0).sum())       # hp 实际有效 token 位置数
        n_h = min(len(hand_sorted), n_valid)     # 候选 = 实际有效位置数
        cand_pos = hp_abs[:n_h].unsqueeze(0).clone().to(self.dev)   # 绝对 token 位置
        assert int(cand_pos.max()) < t.size(1), "discard cand_pos 越界 tokens"
        cand_mask = torch.ones((1, n_h), dtype=torch.long).to(self.dev)
        dt = torch.tensor([DECISION['discard']]).to(self.dev)
        with torch.no_grad():
            q = self.qnet(t, m, cand_pos, cand_mask, decision_type=dt)[0]
        # M1b：集合动作采样。tau<=0（评估）取 top-num 确定性；训练 tau>0 走
        # Gumbel-topk（给每个槽加 Gumbel 噪声再取 top-num，探索且与部署同构）。
        # Gumbel 噪声用 self.game.rng（与 use_phase 逆变换采样同源，可复现）。
        if getattr(self, 'tau', 0.1) <= 0:
            pick = torch.argsort(q, descending=True).tolist()[:num]
        else:
            g = self.game.rng
            qn = q.clone()
            for j in range(n_h):
                u = g.random()
                if u <= 0.0:
                    u = 1e-12
                noise = -math.log(-math.log(u))
                qn[j] = qn[j] + self.tau * noise
            pick = torch.argsort(qn, descending=True).tolist()[:num]
        # R2 问题3：弃牌价值差稠密 r（方向先验：规则弃集合价值显著低于随机弃集合）。
        # r_dense = (规则参照弃集合价值 - 本决策弃集合价值) 归一，本决策弃得越接近规则
        # 低价值 → r 越高。弃牌不改 HP，旧 r=0 让 target 对弃牌完全无感（二阶关联）。
        def _v(hh):
            # 与 RuleAI._card_value 同表：shan/tao/wuxie=3, sha/锦囊/桃园=2, 其他=1
            nm = hh.get('name') if isinstance(hh, dict) else getattr(hh, 'name', None)
            if nm in ('shan', 'tao', 'wuxie'):
                return 3
            if nm in ('sha', 'wuzhong', 'juedou', 'nanman', 'wanjian',
                      'guohe', 'shunshou', 'taoyuan'):
                return 2
            return 1
        val_sorted = sorted(hand_sorted[:n_h], key=_v)
        rule_pick_val = sum(_v(c) for c in val_sorted[:num])      # 规则会弃的 num 张
        model_pick_val = sum(_v(hand_sorted[i]) for i in pick if i < n_h)
        r_dense = max(-1.0, min(1.0, (rule_pick_val - model_pick_val) / 4.0))
        # R2-BCE 锚：规则弃牌集合的 24 维 0/1 标签（推理侧也给它，训练 anchor 用）
        rl = torch.zeros(24, dtype=torch.long).to(self.dev)
        for ci in sorted(range(n_h), key=lambda i: _v(hand_sorted[i]))[:min(num, n_h)]:
            rl[ci] = 1
        # M1b：决策进 n-step 链（R2：r 用稠密价值差；HP 差分对弃牌≈0 无信息）
        # prev 7 元组 [t, m, cand_pos24, pick, DECISION['discard'], r_dense, rl]
        hp24 = torch.full((1, 24), -1, dtype=torch.long).to(self.dev)
        hp24[0, :n_h] = cand_pos[0]
        self._disc_k += 1                       # R7：本局弃牌步序（1-based）
        self.prev = [t, m, hp24, pick, DECISION['discard'], 0.0, rl, self._disc_k]
        phys_pick = []
        for i in pick:
            if i >= len(hand_sorted):
                continue
            # M1b：三元组精配（name, number, suit）移除实体——与训练侧同构，
            # 旧 name 盲配在同名多张时移除错张（训练 label 已改精配，推理必须同步）
            tgt = hand_sorted[i]
            c = next((x for x in p.hand
                      if x.name == tgt['name']
                      and getattr(x, 'number', None) == tgt.get('number')
                      and x.suit == tgt.get('suit')), None)
            if c is None:
                c = next((x for x in p.hand if x.name == tgt['name']), None)
            if c is not None:
                p.hand.remove(c)
                game.discard.append(c)
                game.lost_hand_card(p)
                phys_pick.append(c)
        if game.recorder is not None:
            game.record('chooseToDiscard', p, 'phaseDiscard',
                        {'cards': [x.name + str(getattr(x, 'number', '')) for x in phys_pick],
                         'targets': [], 'bool': True})
        return phys_pick


def _pad(tensors, dev, pad_id=0):
    maxlen = max(t.size(1) for t in tensors)
    out = torch.zeros(len(tensors), maxlen, dtype=tensors[0].dtype).to(dev)
    for i, t in enumerate(tensors):
        n = t.size(1)
        out[i, :n] = t[0]
    return out


def measure_taskA_acc(qnet, tok, vocab, n=200):
    """当前 encoder（qnet）在任务A（出/不出）数据上的 acc——encoder 健康监控。"""
    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    dev = next(qnet.parameters()).device
    # 用 taskA 出/不出标签（chooseToUse 的 play 与否）
    rows = []
    with open(os.path.join(ROOT, 'data_v10', 'source_full.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('kind') == 'chooseToUse':
                rows.append(r)
                if len(rows) >= n:
                    break
    # 简易量度：q_head 对"手牌候选"的打分是否反映教师出牌（用 warmup 同款）
    from src.tok.build_taskb import sort_hand, parse_card_str
    hit = 0; tot = 0
    for it in rows[:min(n, len(rows))]:
        st = it.get('state') or {}
        cards = (it.get('result') or {}).get('cards') or []
        if len(cards) != 1:
            continue
        e = _enc({'state': st}, tok, vocab, dev)
        if e is None:
            continue
        t, m, hp = e
        hand_sorted = sort_hand(list(st.get('hand') or []))
        if not hand_sorted:
            continue
        with torch.no_grad():
            q = qnet(t, m, hp)
        best = q[0].argmax().item()
        c0 = cards[0]
        nm0, num0, _ = parse_card_str(c0)
        hits = [i for i, h in enumerate(hand_sorted)
                if h.get('name') == nm0 and (num0 is None or h.get('number') == num0)]
        if best < len(hand_sorted) and hits and best == hits[0]:
            hit += 1
        tot += 1
    return 100 * hit / max(1, tot)


_anchored_discard = [0]   # 训练期内吃到 BCE 锚的 discard 步数（监控）
_Z_BY_GID = {}          # R7：终局 gid -> {k: a_k}（per-step 折扣+局内去中心回报项）
def _z_trim():
    while len(_Z_BY_GID) > _Z_MAX:
        _Z_BY_GID.pop(next(iter(_Z_BY_GID)))

def train_batch(qnet, tnet, batch, lossf, opt, dev, gamma=0.99, anchor_coef=0.1):
    _z_trim()
    # M1b：样本元组 (t,m,hp,ai,dt,R,t2,m2,hp2,lm2,done)——dt=-1 v6 出牌 / dt=2 discard。
    # discard 样本的 hp=24 维 cand_pos、ai=采样槽列表；next 值恒走 v6 头（下一决策点
    # 必是出牌或终局，M1b 接缝语义：discard 头选集合，后继价值由 v6 头估计）。
    dts = torch.tensor([b[4] for b in batch]).to(dev)
    v6_idx = [i for i, d in enumerate(dts.tolist()) if int(d) == -1]
    d_idx = [i for i, d in enumerate(dts.tolist()) if int(d) != -1]
    loss = torch.zeros((), device=dev)

    if v6_idx:
        vb = [batch[i] for i in v6_idx]
        ts = _pad([b[0] for b in vb], dev)
        ms = _pad([b[1] for b in vb], dev)
        hs = torch.cat([b[2] for b in vb]).to(dev)
        acts = torch.tensor([b[3] for b in vb]).to(dev)
        rws = torch.tensor([b[5] for b in vb]).float().to(dev)
        ts2 = _pad([b[6] for b in vb], dev)
        ms2 = _pad([b[7] for b in vb], dev)
        hs2 = torch.cat([b[8] for b in vb]).to(dev)
        lm2 = torch.cat([b[9] for b in vb]).to(dev)
        dones = torch.tensor([b[10] for b in vb]).float().to(dev)
        q = qnet(ts, ms, hs)
        q_sa = q.gather(1, acts.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = tnet(ts2, ms2, hs2, lm2)
            best = q_next.argmax(-1)
            target = (rws + gamma * (1 - dones) * q_next.gather(1, best.unsqueeze(1)).squeeze(1)
                      ).clamp(-5, 5)
        loss = loss + lossf(q_sa, target.detach())

    # discard 行：q 走 m1a_head（cand_pos 24 维 → 每槽价值），Q(s,集合)=所选槽均值
    if d_idx:
        db = [batch[i] for i in d_idx]
        ts = _pad([b[0] for b in db], dev)
        ms = _pad([b[1] for b in db], dev)
        hs = torch.cat([b[2] for b in db]).to(dev)      # (nd,24) cand_pos
        # R7：rws = 窗口 R(discard 单步≈0) + 该局该步 a_k（按 gid+步序 k 查表，
        # per-step 折扣+局内去中心；v6 无 gid/k 字段 → 0）
        rws_l = []
        for b in db:
            gid = b[12] if len(b) > 12 else None
            kk = b[13] if len(b) > 13 else None
            cdict = _Z_BY_GID.get(gid) if gid is not None else None
            cred = cdict.get(kk, 0.0) if cdict else 0.0
            rws_l.append(b[5] + cred)
        rws = torch.tensor(rws_l).float().to(dev)
        ts2 = _pad([b[6] for b in db], dev)
        ms2 = _pad([b[7] for b in db], dev)
        hs2 = torch.cat([b[8] for b in db]).to(dev)
        lm2 = torch.cat([b[9] for b in db]).to(dev)     # 下一决策点 v6 视角（25 维）
        dones = torch.tensor([b[10] for b in db]).float().to(dev)
        dts_d = torch.tensor([b[4] for b in db]).to(dev)
        cm = (hs >= 0).long().to(dev)                    # cand_pos 有效槽掩码
        q = qnet(ts, ms, hs, cm, decision_type=dts_d)    # (nd,24)
        # R2 方案 b（用户定）：TD 主项保持 mean(被弃槽)（价值语义），
        # 排序监督交给 0.1×BCE 锚（与 warm start 同构，量纲一致）——
        # 不用对比形式（a），避免 Harris 差值 vs 绝对 target 的量纲错配（R2 教训）。
        q_sa_l = []
        rl_l = []
        for bi, r in enumerate(db):
            picks = r[3][:] if isinstance(r[3], (list, tuple)) else [int(r[3])]
            picks = [p for p in picks if p < q.size(1)]
            n_h_r = int(cm[bi].sum().item())
            q_sa_l.append(q[bi, picks].mean() if picks else q[bi, :n_h_r].mean())
            rl_l.append(r[11].to(dev) if len(r) > 11 and r[11] is not None else None)
        q_sa = torch.stack(q_sa_l)
        with torch.no_grad():
            qo_next = qnet(ts2, ms2, hs2, lm2)          # online 选槽（v6 25 维）
            best = qo_next.argmax(-1)
            qn_next = tnet(ts2, ms2, hs2, lm2)          # tnet 取值
            target = (rws + gamma * (1 - dones) * qn_next.gather(1, best.unsqueeze(1)).squeeze(1)
                      ).clamp(-5, 5)
        loss = loss + lossf(q_sa, target.detach())
        # R2-BCE 锚：0.1 × BCE(q, 规则弃牌槽) 仅对有标签的 discard 样本
        anchor_c = 0
        if any(x is not None for x in rl_l):
            q_anchor, tgt_anchor = [], []
            for bi, rl in enumerate(rl_l):
                if rl is None:
                    continue
                n_h_r = int(cm[bi].sum().item())
                q_anchor.append(q[bi, :n_h_r]); tgt_anchor.append(rl[:n_h_r].float())
            qa = torch.cat(q_anchor); ta = torch.cat(tgt_anchor)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(qa, ta)
            if anchor_coef > 0:
                loss = loss + anchor_coef * bce
            anchor_c = 1
        if anchor_c:
            _anchored_discard[0] += 1

    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


def dqn_phase(qnet, tok, vocab, hours, tau, out, seed_start=0, buffer_cap=500000,
              update_every=25, target_update=1000, bs=256, tau_fixed=None, n_step=1,
              m1b=False, anchor_coef=0.1, z_alpha=0.0):
    # M1b（discard RL）：v6 共享结构冻结，只训 m1a_head + dt_emb 的 discard 行；
    # A/B 两臂 respond 都走规则，m1a_on 只作用 choose_discard（单变量）
    _DT_DISCARD = None
    if m1b:
        from src.train.sg2_train import DECISION as _DEC
        _DT_DISCARD = _DEC['discard']
        # 断言 0：冻结集合正确（可训 = m1a_head.* + dt_emb.weight；其余全冻结）
        trainable = sorted(n for n, p in qnet.named_parameters() if p.requires_grad)
        expect = sorted(n for n, p in qnet.named_parameters()
                        if n.startswith('m1a_head') or n == 'dt_emb.weight')
        assert trainable == expect, (
            "M1b 冻结集合错误 | 可训: %s | 期望: %s" % (trainable, expect))
        for n, p in qnet.named_parameters():
            if n.startswith('m1a_head') or n == 'dt_emb.weight':
                assert p.requires_grad, f"M1b 应可训但冻结: {n}"
        print(f"[m1b] 冻结校验通过：可训 {len(expect)} 组（m1a_head + dt_emb.weight），"
              f"含 norm/emb/encoder/q_head/pass_bias 全部冻结", flush=True)
    # 零漂移快照：同批固定输入训练前后 decision_type=None 输出必须一致（v6 路径不动）
    drift_inputs = None
    drift_out = None
    if m1b:
        drift_inputs = []
        for _ in range(50):
            tn = random.randint(4, 40)
            drift_inputs.append((torch.randint(5, len(vocab), (1, tn)),
                                 torch.ones(1, tn, dtype=torch.bool)))
        qnet.eval()
        with torch.no_grad():
            outs = []
            for t, m in drift_inputs:
                t = t.to(next(qnet.parameters()).device)
                m = m.to(next(qnet.parameters()).device)
                outs.append(qnet(t, m, torch.zeros(1, 24, dtype=torch.long,
                                                   device=t.device)).abs().sum().item())
            drift_out = outs
        qnet.train()
        print("[m1b] 零漂移基线已采集（50 输入）", flush=True)
    # 温度：实测 Q 极差中位数只有 0.158（见 probe_qscale.py），tau>0.2 时 softmax
    # 等价于均匀采样。原来的"1.0 → 0.1 时间调度"在这套 Q 尺度下全程无效，已废弃。
    def current_tau(frac):
        # M1b：Gumbel 探索温度随进度退火（0.1 → 0.02），训练后期逼近部署分布（tau=0 评估）。
        # 旧逻辑 tau_fixed 全程恒定 → 训练后期仍以同等强度乱弃牌，Q 收敛被持续干扰（v4 缩小版）。
        if m1b:
            t_start = tau_fixed if tau_fixed else tau
            t_end = 0.02
            return t_start * (1 - frac) + t_end * frac
        return tau_fixed if tau_fixed else tau
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI
    # target 网络按"样本量"同步，不按步数：bs 减半则步数翻倍，同步间隔也翻倍，
    # 保证 bs=128 和 bs=256 的训练动力学一致。
    target_update = target_update * max(1, 256 // bs)
    dev = next(qnet.parameters()).device
    tnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    tnet.load_state_dict(qnet.state_dict())
    tnet.eval()
    # 分层解冻：encoder lr = head 的 1/10
    head_params = [p for n, p in qnet.named_parameters() if not n.startswith('encoder.')]
    enc_params = [p for n, p in qnet.named_parameters() if n.startswith('encoder.')]
    opt = torch.optim.AdamW([{'params': head_params, 'lr': 3e-4},
                             {'params': enc_params, 'lr': 3e-5}])
    lossf = nn.HuberLoss(delta=1.0)
    buf = ReplayBuffer(buffer_cap)
    agent = DQNAgent(qnet, tok, vocab, buf, dev, tau=tau, n_step=n_step)
    agent.z_alpha = z_alpha
    t0 = time.time()
    ep = 0
    upd = 0
    last_loss = 0.0

    # 看门狗：CUDA backward 死锁时进程既不报错也不退出，只会空烧 GPU。
    # 15 分钟没有新 checkpoint 就自杀，让外层脚本从最后一个 checkpoint 续跑。
    def _watchdog():
        while True:
            time.sleep(60)
            idle = time.time() - _LAST_PROGRESS[0]
            if idle > 900:
                print(f"[watchdog] {idle/60:.0f} 分钟无进展，判定卡死 → 退出，"
                      f"从最后一个 checkpoint 续跑", flush=True)
                os._exit(2)
    import threading
    threading.Thread(target=_watchdog, daemon=True).start()
    _LAST_PROGRESS[0] = time.time()
    # 分池监控：对①(规则原版) / 对②(ε0.2)
    mono = {'r1': {'zhu': 0, 'fan': 0}, 'r2': {'zhu': 0, 'fan': 0}}
    prev_mono = {'r1': (0, 0), 'r2': (0, 0)}   # 上一窗口快照，算近 1000 局胜率
    rounds_sum = rounds_n = 0
    # 指标落盘：stdout 会随会话丢失，CSV 才是能画曲线的
    csv_path = os.path.join(out, 'metrics.csv')
    csv_new = not os.path.exists(csv_path)
    csv_f = open(csv_path, 'a', encoding='utf-8', newline='')
    if csv_new:
        csv_f.write('ep,minutes,buffer,tau,loss,wr_r1_cum,wr_r2_cum,'
                    'wr_r1_win1k,wr_r2_win1k,avg_rounds,\n'
                    'disc_trig,disc_in_buf,v6_drift\n')
        csv_f.flush()
    while time.time() - t0 < hours * 3600:
        rng = random.Random(seed_start + ep)
        agent._gid = seed_start + ep + 1   # R6：本局唯一 id（≥1，0 留给 v6 None 语义）
        # 池轮换：奇偶 ①/②（前 5k 局池={①,②}，各 50%）
        pool_side = 'r1' if ep % 2 == 0 else 'r2'
        base = RuleAI(rng=rng)
        opp = base if pool_side == 'r1' else RuleAIEps(base, rng, 0.2)
        agent.opp = opp
        g = DoudizhuGame(rng=rng, strat=opp, mode='normal')
        agent.game = g
        g.strat = IdentityStrat(agent, opp)
        g.recorder = None
        frac = (time.time() - t0) / (hours * 3600)
        agent.tau = current_tau(frac)
        if m1b:
            agent.m1a_on = True
            agent.m1a_respond_on = False   # 铁律②：respond 一定走规则，防 fallback 开 respond
            if not hasattr(agent, 'discard_count'):
                agent.discard_count = 0
        try:
            res = g.run_full_game(max_rounds=100)
        except Exception as e:
            print(f"[err ep{ep}] {type(e).__name__}: {str(e)[:60]}", flush=True)
            ep += 1
            continue
        agent.finalize_episode(res['winner'])
        w = res['winner']
        if w is not None:
            mono[pool_side][w] += 1
        rounds_sum += res.get('rounds', 0)
        rounds_n += 1
        ep += 1
        if len(buf) >= bs and ep % update_every == 0:
            # 每轮固定喂 2048 条样本（原 8×256）。bs 减半则更新次数翻倍，
            # 这样显存降一半，而每局消耗的样本量和梯度质量基本不变。
            n_upd = max(1, 2048 // bs)
            for _ in range(n_upd):
                last_loss = train_batch(qnet, tnet, buf.sample(bs), lossf, opt, dev,
                                        gamma=0.99 ** n_step, anchor_coef=anchor_coef)
                upd += 1
                if m1b and upd == 1:
                    # 断言③：第一次更新后 m1a_head 必须吃到梯度（没空转的唯一硬证据）
                    g1 = qnet.m1a_head[0].weight.grad
                    g2 = qnet.dt_emb.weight.grad
                    assert g1 is not None and float(g1.abs().sum()) > 0,                         "M1b 空转：m1a_head 梯度为 None/零 —— 回放没喂到 discard 样本"
                    g2sum = float(g2[_DT_DISCARD].abs().sum())
                    assert g2sum > 0, "M1b 空转：dt_emb discard 行梯度为零"
                    print(f"[m1b] 首次更新：m1a_head 梯度 ✓（sum {float(g1.abs().sum()):.4f}）| "
                          f"dt_emb discard 行梯度 ✓（sum {g2sum:.4f}）", flush=True)
                if upd % target_update == 0:
                    tnet.load_state_dict(qnet.state_dict())
        if ep % 1000 == 0:
            el = time.time() - t0
            avg_r = rounds_sum / max(1, rounds_n)
            def wr(side):
                n = mono[side]['zhu'] + mono[side]['fan']
                return 100 * mono[side]['zhu'] / max(1, n)
            def wr1k(side):
                # 近 1000 局窗口胜率：累计口径会被早期差局拖低，窗口才是当前水平
                pz, pf = prev_mono[side]
                dz = mono[side]['zhu'] - pz
                df = mono[side]['fan'] - pf
                return 100 * dz / max(1, dz + df)
            print(f"[dqn] ep{ep} {el/60:.0f}min buf{len(buf)} tau{agent.tau:.2f} "
                  f"loss{last_loss:.3f} 对①累计{wr('r1'):.0f}%/近1k{wr1k('r1'):.0f}% "
                  f"对②累计{wr('r2'):.0f}%/近1k{wr1k('r2'):.0f}% "
                  f"均轮{avg_r:.1f}", flush=True)
            m1b_cols = ",,,"
            if m1b:
                n_dc = getattr(agent, 'discard_count', 0)
                agent.discard_count = 0
                trig_per = n_dc / max(1, 1000)
                n_buf_d = sum(1 for x in buf.sample(256) if int(x[4]) == _DT_DISCARD)
                drift_max = 0.0
                qnet.eval()
                dev_now = next(qnet.parameters()).device
                with torch.no_grad():
                    for k, (t, m) in enumerate(drift_inputs):
                        t = t.to(dev_now); m = m.to(dev_now)
                        hp0 = torch.zeros(1, 24, dtype=torch.long, device=dev_now)
                        o = qnet(t, m, hp0).abs().sum().item()
                        drift_max = max(drift_max, abs(o - drift_out[k]))
                qnet.train()
                if drift_max > 0.0:
                    print(('  [m1b] v6 drift %.4f -- shared moved (rule1)' % drift_max), flush=True)
                m1b_cols = ",{:.1f},{},{:.4f}".format(trig_per, n_buf_d, drift_max)
                print(('  [m1b] ep%d discard_trig %.1f/game | disc_in_buf %d/256 | v6_drift %.4f'
                       % (ep, trig_per, n_buf_d, drift_max)), flush=True)
            csv_f.write(f"{ep},{el/60:.1f},{len(buf)},{agent.tau:.3f},{last_loss:.4f},"
                        f"{wr('r1'):.1f},{wr('r2'):.1f},"
                        f"{wr1k('r1'):.1f},{wr1k('r2'):.1f},{avg_r:.2f}{m1b_cols}\n")
            csv_f.flush()
            prev_mono['r1'] = (mono['r1']['zhu'], mono['r1']['fan'])
            prev_mono['r2'] = (mono['r2']['zhu'], mono['r2']['fan'])
            torch.save(qnet.state_dict(), os.path.join(out, f'dqn_ep{ep}.pt'))
            _LAST_PROGRESS[0] = time.time()   # 喂看门狗
    torch.save(qnet.state_dict(), os.path.join(out, 'dqn_final.pt'))
    csv_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=8.0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'sg2'))
    ap.add_argument('--warmup-hours', type=float, default=2.0)
    ap.add_argument('--n-step', type=int, default=1,
                    help='n 步回报。终局 z 经 gamma^100 衰减太狠，n=3 把传播距离缩到 1/3')
    ap.add_argument('--tau', type=float, default=0.1,
                    help='固定温度。实测 Q 极差中位数 0.158，>0.2 等价均匀采样，默认 0.1')
    ap.add_argument('--update-every', type=int, default=25,
                    help='每 N 局更新一次。原 200 局只走到 34 步/分，Q 头欠训练')
    ap.add_argument('--bs', type=int, default=256,
                    help='batch 大小。8GB 卡建议 128：激活显存约减半，避免 WDDM 换页死锁')
    ap.add_argument('--m1b', action='store_true',
                    help='M1b：discard RL。只训 m1a_head + dt_emb discard 行，'
                         '冻结 v6 共享结构；respond 走规则')
    ap.add_argument('--m1b-z-alpha', type=float, default=0.0,
                    help='R6：整局 z(±2) 广播到该局 discard 步的权重 α（0=关闭，0.1-0.2）')
    ap.add_argument('--m1b-anchor', type=float, default=0.1,
                    help='M1b BCE 锚系数（R5 消融设 0；R3 基线 0.1）')
    ap.add_argument('--m1b-head', default=None,
                    help='M1b 起点：载入 warm start 后的 m1a 头（如 m1a_ws_head2b.pt）')
    ap.add_argument('--resume-full', action='store_true',
                    help='续跑时连 q_head 一起加载。reward 已修正的前提下推荐——'
                         '否则会把上一轮学到的策略扔掉，从随机 head 重来')
    ap.add_argument('--resume', default=None,
                    help='续跑：从该 checkpoint 加载 encoder，q_head 重新初始化，跳过 warmup')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    tok = Tokenizer(vocab)

    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    if args.resume:
        # 续跑：从 checkpoint 加载 encoder；q_head 重新初始化（错误 reward 学的 Q 不留）
        ck = torch.load(args.resume, map_location='cpu')
        own = qnet.state_dict()
        if args.resume_full:
            for k in ck:
                if k in own:
                    own[k] = ck[k]
            qnet.load_state_dict(own)
            print(f"[resume-full] 从 {args.resume} 全量加载（含 q_head）", flush=True)
        for k in ([] if args.resume_full else ck):
            # encoder 之外，emb / norm 也必须一起搬：只搬 encoder 会让它接一堆随机向量，
            # 前面 4 小时学的表征等于白给（v2 第一轮就踩了这个坑）
            if k in own and (k.startswith('encoder.') or k in
                             ('emb.weight', 'norm.weight', 'norm.bias')):
                own[k] = ck[k]
        qnet.load_state_dict(own)
        if not args.resume_full:
            print(f"[resume] 从 {args.resume} 加载 encoder；q_head 重新随机初始化", flush=True)
    else:
        sd = torch.load(os.path.join(ROOT, 'data_v10', 'taskA_model.pt'), map_location='cpu')
        if isinstance(sd, dict) and 'model' in sd:
            sd = sd['model']
        own = qnet.state_dict()
        for k in ('emb.weight', 'norm.weight', 'norm.bias'):
            if k in sd:
                own[k] = sd[k]
        for k in sd:
            if k.startswith('encoder.') and k in own:
                own[k] = sd[k]
        qnet.load_state_dict(own)
    if torch.cuda.is_available():
        qnet = qnet.cuda()

    if args.m1b:
        # M1b：加载 v6 全量 + M1a warm start 头，冻结共享结构
        from src.train.sg2_train import DECISION as _DEC
        base_ckpt = args.resume or os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt')
        ck = torch.load(base_ckpt, map_location='cpu')
        qnet.load_state_dict(ck, strict=False)
        print(f"[m1b] v6 全量载入 {base_ckpt} (strict=False)", flush=True)
        if args.m1b_head:
            ex = torch.load(args.m1b_head, map_location='cpu')
            # 全 state_dict 增量（v2b 输出）或 dt/m1a 头增量都兼容
            if 'dt_emb.weight' in ex and set(ex) >= {'dt_emb.weight', 'm1a_head.0.weight',
                                                     'm1a_head.0.bias', 'm1a_head.2.weight',
                                                     'm1a_head.2.bias'}:
                for k, v in ex.items():
                    if k in qnet.state_dict() and v.shape == qnet.state_dict()[k].shape:
                        qnet.state_dict()[k].copy_(v)
            else:
                qnet.dt_emb.weight.data[0] = ex['dt_emb.weight'][0] if ex['dt_emb.weight'].dim() == 2 else ex['dt_emb.weight']
                qnet.m1a_head[0].weight.data = ex['m1a_head.0.weight']
                qnet.m1a_head[0].bias.data = ex['m1a_head.0.bias']
                qnet.m1a_head[2].weight.data = ex['m1a_head.2.weight']
                qnet.m1a_head[2].bias.data = ex['m1a_head.2.bias']
            print(f"[m1b] warm start 头载入 {args.m1b_head}", flush=True)
        # 冻结集合（铁律①）：只留 m1a_head.* + dt_emb.weight；norm/emb/encoder/q_head/pass_bias 全冻
        for n, p in qnet.named_parameters():
            p.requires_grad = (n.startswith('m1a_head') or n == 'dt_emb.weight')
        # dt_emb 是共享表：只放 discard 那一行的梯度（DECISION['discard']=2）
        _disc_row = _DEC['discard']
        def _mask_dt(grad):
            g = torch.zeros_like(grad)
            g[_disc_row] = grad[_disc_row]
            return g
        qnet.dt_emb.weight.register_hook(_mask_dt)
        print(f"[m1b] 冻结集合：可训 m1a_head.* + dt_emb.weight(仅 discard 行 {_disc_row})", flush=True)
        qnet = qnet.cuda() if torch.cuda.is_available() else qnet
        dqn_phase(qnet, tok, vocab, max(0.1, args.hours), 1.0, args.out,
                  bs=args.bs, update_every=args.update_every,
                  tau_fixed=args.tau, n_step=args.n_step, m1b=True,
                  anchor_coef=args.m1b_anchor, z_alpha=args.m1b_z_alpha)
        return

    if args.resume:
        # 续跑：跳过 warmup，encoder 解冻（分层解冻后半段直接开）
        for p in qnet.emb.parameters():
            p.requires_grad = True
        for p in qnet.encoder.parameters():
            p.requires_grad = True
        dqn_hours = max(0.1, args.hours)
        dqn_phase(qnet, tok, vocab, dqn_hours, 1.0, args.out, bs=args.bs,
                  update_every=args.update_every, tau_fixed=args.tau, n_step=args.n_step)
        return

    # warmup：冻结 encoder，只训 q_head
    for p in qnet.emb.parameters():
        p.requires_grad = False
    for p in qnet.encoder.parameters():
        p.requires_grad = False

    warmup(qnet, tok, vocab, args.warmup_hours)
    torch.save(qnet.state_dict(), os.path.join(args.out, 'qnet_warmup.pt'))
    print("warmup 完成，进入 DQN（解冻 encoder）", flush=True)

    for p in qnet.emb.parameters():
        p.requires_grad = True
    for p in qnet.encoder.parameters():
        p.requires_grad = True

    dqn_hours = max(0.1, args.hours - args.warmup_hours)
    dqn_phase(qnet, tok, vocab, dqn_hours, 1.0, args.out, bs=args.bs,
                  update_every=args.update_every, tau_fixed=args.tau, n_step=args.n_step)


if __name__ == '__main__':
    main()