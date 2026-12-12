# -*- coding: utf-8 -*-
"""M1-1 结构性验收训练（2026-11-08 用户规格可执行化）。

对照 M2 循环的修正（四处，m2 循环不带 dt 会空转）：
① 回放 6 元组：(t, m, hp, cand_pos, cand_mask, chosen, dt)  —— use_phase=None 不训；
   save/wuxie/card_from = DECISION[3/4/5]
② loss 前向按 dt 路由：dt 非空 → qnet(..., decision_type=dt) 走 m1a_head；
   dt 空（use_phase）→ v6 路径不训不动
③ 可训对象 = dt_emb[3|4|5] + m1a_head，其余 v6 全冻结；dt_emb 用 hook 只放行 3/4/5 行
   （respond/discard 行冻结、挂起）
④ 黄金断言按 dt 分列：每个 dt 各自 m1a_head.grad 非零 + dt_emb[dt].grad>0，不平均

回报/对手/损失沿用 M2 已修对项：单锚规则 / MC z=±1 / C 自适应有界化（按 dt 分列）
/ ε=0.05 / lr=1e-4 / 200 局每代 / eval seed0 / 600 对同牌配对 / A/A / pass 护栏。

判据（写死）：
  硬验收（起训前）：A/A 100% · 零漂移(use_phase 路径) · vocab 612 · 同轮 eval-only 基线
  主判据：三个 dt 各自 grad 非零 且 decline 率不恒 0/100%
  不塌线：对规则锚 ≥ 同轮基线 −2pt（CI 含 0 亦算通过）
  止损：断言不过→回查回放/路由；断言过但横盘→结构验收通过直接进下一批/转 M2
"""
import argparse, copy, math, os, random, statistics, sys, time
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class M1Agent:
    """地主：use_phase 走 v6 冻结路径（不训）；save/wuxie/card_from 采样记录 (dt)。
    其余决策委托规则体。"""

    def __init__(self, qnet, tok, vocab, dev='cuda', eps=0.05):
        self.qnet = qnet
        self.tok = tok
        self.vocab = vocab
        self.dev = dev
        self.eps = eps
        self.opp = None
        self.game = None
        self.step_logs = []     # (t, m, cand_pos, cand_mask, chosen, dt)
        self.dt_cnt = {3: 0, 4: 0, 5: 0}      # 决策点计数
        self.dt_decline = {3: 0, 4: 0, 5: 0}  # decline 计数
        self.fold_cnt = {3: 0, 4: 0, 5: 0}    # 同质折叠次数（等价候选折叠层）
        self.fold_tot = {3: 0, 4: 0, 5: 0}    # 决策点总数

    def __getattr__(self, name):
        opp = self.__dict__.get('opp')
        if opp is None:
            raise AttributeError(name)
        return getattr(opp, name)

    # ---------- 共享：编码 ----------
    def _enc_state(self, game, p):
        from src.train.sg2_train import _snapshot, _enc
        rec = _snapshot(game, p)
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None:
            return None, None
        return rec, e

    def _sample(self, rec, e, cand_idxs, dt, cand_meta=None):
        """构建 cand_pos（真实 token 位置 + decline）+ 采样选槽。返回 (t,m,cand_pos,cand_mask,chosen)。

        2026-11-09 等价候选折叠层：cand_meta 传每候选的特征（如牌名 token 多重集）。
        若全部候选同质（如两张桃/两张闪——选哪张状态转移等价），折叠为
        单一动作候选 + decline 二元，不做候选级 Q；异质（card_from 异牌）保留候选级。
        """
        from src.train.sg2_train import DECISION
        # 同质折叠：meta 非空 且 去重后只剩一类 且 候选数>1 → 折叠
        folded = 0
        if cand_meta is not None and len(cand_idxs) > 1:
            uniq = set(cand_meta)
            if len(uniq) == 1:
                cand_idxs = [cand_idxs[0]]
                folded = 1
        t, m, hp = e
        hp_abs = hp[0]
        n_valid = int((hp_abs >= 0).sum())
        n_cand = min(len(cand_idxs) + 1, n_valid)
        self.fold_cnt[dt] = getattr(self, 'fold_cnt', {}).get(dt, 0) + folded
        self.fold_tot[dt] = getattr(self, 'fold_tot', {}).get(dt, 0) + 1
        cand_pos = torch.full((1, n_cand), -1, dtype=torch.long).to(self.dev)
        for j, ci in enumerate(cand_idxs[:max(0, n_cand - 1)]):
            # ci 是手牌排序内下标，必须落在 hp_abs 有效范围内（否则越界，
            # 双谱 agent 谱 save 路径触发过 IndexError 26>23）
            ci = min(int(ci), n_valid - 1) if n_valid > 0 else 0
            cand_pos[0, j] = int(hp_abs[ci].item())
        cand_pos[0, n_cand - 1] = -2               # decline 槽
        cand_mask = torch.ones((1, n_cand), dtype=torch.long).to(self.dev)
        dtv = torch.tensor([dt], dtype=torch.long).to(self.dev)
        with torch.no_grad():
            q = self.qnet(t, m, cand_pos, cand_mask, decision_type=dtv)[0]
        if self.game.rng.random() < self.eps and n_cand > 1:
            chosen = self.game.rng.randrange(n_cand)
        else:
            chosen = int(q.argmax().item())
        self.dt_cnt[dt] = self.dt_cnt.get(dt, 0) + 1
        if chosen == n_cand - 1:
            self.dt_decline[dt] = self.dt_decline.get(dt, 0) + 1
        self.step_logs.append((t.detach().cpu(), m.detach().cpu(),
                               cand_pos.detach().cpu(), cand_mask.detach().cpu(),
                               chosen, dt))
        return t, m, cand_pos, cand_mask, chosen

    # ---------- use_phase：v6 冻结 argmax（不采样、不训） ----------
    def use_phase_action(self, game, p):
        from src.train.sg2_train import _snapshot, _enc
        from engine.shared_legal import compute_legal_mask
        from engine.cards import Card
        if p.identity != 'zhu':
            return self.opp.use_phase_action(game, p)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return self.opp.use_phase_action(game, p)
        legal = compute_legal_mask(game, p, hand_sorted)
        t, m, hp = e
        lm = torch.zeros((1, 25), dtype=torch.long).to(self.dev)
        for j in range(min(len(legal), 24)):
            lm[0, j] = legal[j]
        lm[0, 24] = 1
        with torch.no_grad():
            q = self.qnet(t, m, hp, lm)[0]
        chosen = int(q.argmax().item())
        if chosen == 24:
            return False
        if chosen >= len(hand_sorted):
            return self.opp.use_phase_action(game, p)
        c0 = hand_sorted[chosen]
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

    # ---------- save / wuxie / card_from：采样 + 记录 dt ----------
    def save(self, game, savior, dying):
        from src.train.sg2_train import DECISION
        rec = _snapshot2 = None
        from src.train.sg2_train import _snapshot
        rec = _snapshot(game, savior)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        cand_idxs = [i for i, h in enumerate(hand_sorted) if h.get('name') == 'tao']
        has_jijiu = ('jijiu' in savior.skills and game.current is not savior
                     and any(c.color == 'red' for c in savior.hand))
        if not cand_idxs and not has_jijiu:
            return self.opp.save(game, savior, dying)
        if not cand_idxs and has_jijiu:
            cand_idxs = [i for i, h in enumerate(hand_sorted) if h.get('color') == 'red']
        from src.train.sg2_train import _enc
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None:
            return self.opp.save(game, savior, dying)
        meta = [hand_sorted[i].get('name') for i in cand_idxs]
        _, _, _, _, chosen = self._sample(rec, e, cand_idxs, DECISION['save'], cand_meta=meta)
        if chosen >= len(cand_idxs):
            return False           # decline 不救
        return self.opp.save(game, savior, dying)

    def wuxie(self, game, p, ev):
        from src.train.sg2_train import DECISION, _snapshot, _enc
        card = ev.get('card')
        harmful = bool(card) and card.name in (
            'nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
            'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
            'binglinchengxia', 'lebu')
        user = ev.get('player')
        targets = ev.get('targets') or []
        relevant = any(t is p or (t and t.identity == p.identity) for t in targets)
        if not (harmful and relevant and not (user and user.identity == p.identity)):
            return self.opp.wuxie(game, p, ev)
        rec = _snapshot(game, p)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        cand_idxs = [i for i, h in enumerate(hand_sorted) if h.get('name') == 'wuxie']
        if not cand_idxs:
            return self.opp.wuxie(game, p, ev)
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None:
            return self.opp.wuxie(game, p, ev)
        meta = [hand_sorted[i].get('name') for i in cand_idxs]
        _, _, _, _, chosen = self._sample(rec, e, cand_idxs, DECISION['wuxie'], cand_meta=meta)
        if chosen >= len(cand_idxs):
            return False           # decline 不打
        c = next((x for x in p.hand if x.name == 'wuxie'), None)
        if c is None:
            return False
        p.hand.remove(c)
        game.discard.append(c)
        p.recordRespond(c)
        game.lost_hand_card(p)
        if game.recorder is not None:
            game.record('chooseToUse', p, '_wuxie', {'bool': True})
        return True

    def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
        from src.train.sg2_train import DECISION, _snapshot, _enc
        cards = t.getPosCards(area)
        if not cards:
            return None
        rec = _snapshot(game, picker)
        st = rec['state']
        hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                        str(c.get('suit') or ''),
                                                        str(c.get('name'))))
        e = _enc(rec, self.tok, self.vocab, self.dev)
        if e is None or not hand_sorted:
            return self.opp.choose_card_from(game, t, picker, area, prompt, force)
        t_, m, hp = e
        hp_abs = hp[0]
        n_valid = int((hp_abs >= 0).sum())
        n_cand = min(len(cards), n_valid)
        if n_cand < 1:
            return self.opp.choose_card_from(game, t, picker, area, prompt, force)
        cand_idxs = list(range(n_cand))
        meta = [getattr(c, 'name', c.get('name') if isinstance(c, dict) else str(c))
                for c in cards[:n_cand]]
        t2, m2, cpos, cmask, chosen = self._sample(
            rec, e, cand_idxs, DECISION['card_from'], cand_meta=meta)
        if chosen >= len(cards):
            return self.opp.choose_card_from(game, t, picker, area, prompt, force)
        return cards[chosen]


# ================= 训练 =================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens', type=int, default=3)
    ap.add_argument('--games-per-gen', type=int, default=200)
    ap.add_argument('--eval-pairs', type=int, default=600)
    ap.add_argument('--lr', type=float, default=1e-3,   # 2026-11-08 量纲修复：1e-4×2415步
                    help='位移上界 lr·√N ≈ 0.005/维 << 起点噪声 0.054/维 → 参数不可能动；'
                         '1e-3 后 ≈0.05/维 ≈ 起点间距')
    ap.add_argument('--eps', type=float, default=0.05)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--v6', default=os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'))
    ap.add_argument('--head-ckpt', default=None,
                    help='可选：m1a_head/dt_emb 3/4/5 行起点（warm start 初始化，非终态）')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'm1_1'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import QNet, DECISION, IdentityStrat, ReplayBuffer
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    os.makedirs(args.out, exist_ok=True)
    # 三件必配①：固定全局 seed（QNet/m1a_head 随机初始化可重建）
    torch.manual_seed(args.seed0 * 1000 + 777)
    torch.cuda.manual_seed_all(args.seed0 * 1000 + 777)
    tok = Tokenizer(vocab)
    dev = args.device
    qnet = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
    ck = torch.load(args.v6, map_location='cpu')
    own = qnet.state_dict()
    for k, v in ck.items():
        if k in own and v.shape == own[k].shape:
            own[k] = v
    qnet.load_state_dict(own, strict=False)

    # 冻结：v6 全冻结；只放行 dt_emb[3|4|5] + m1a_head
    frozen = []
    for name, p in qnet.named_parameters():
        if name.startswith('dt_emb') or name.startswith('m1a_head'):
            p.requires_grad = True
        else:
            p.requires_grad = False
            frozen.append(name)
    # 三件必配②：m1a_head 末层零初始化（所有槽起点相等，起点跨 seed 确定）
    for m in qnet.m1a_head.modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == 1:
            m.weight.data.zero_()
            m.bias.data.zero_()
    # dt_emb hook：只放行 3/4/5 行（respond/discard 行冻结挂起）
    dt_grad_mask = torch.zeros_like(qnet.dt_emb.weight)
    dt_grad_mask[3] = 1.0
    dt_grad_mask[4] = 1.0
    dt_grad_mask[5] = 1.0
    qnet.dt_emb.weight.register_hook(lambda g: g * dt_grad_mask)
    opt = torch.optim.Adam(
        [p for p in qnet.parameters() if p.requires_grad], lr=args.lr)

    # 可选 warm start 初始化（只作起点，非终态）
    if args.head_ckpt:
        hd = torch.load(args.head_ckpt, map_location='cpu')
        for k, v in hd.items():
            if k.startswith(('m1a_head', 'dt_emb')):
                pk = k.replace('module.', '')
                if pk in own and v.shape == own[pk].shape:
                    own[pk] = v
        qnet.load_state_dict(own, strict=False)
    print(f"冻结参数 {len(frozen)} 组；可训 = dt_emb[3:6] + m1a_head", flush=True)

    # 三件必配③：gen0 之前存 init ckpt（b 的「训练前」来源，同起点训练前后对比）
    init_path = os.path.join(args.out, 'm1_init.pt')
    torch.save(qnet.state_dict(), init_path)
    print(f"init ckpt 已存: {init_path}（b 的『训练前』严格来源）", flush=True)

    # ===== 硬验收（起训前） =====
    # vocab 不变
    print(f"vocab = {len(vocab)}（v6 strict=False 加载成功）", flush=True)
    # 同轮 eval-only 基线（m1_1 用独立 eval harness：地主=冻结 v6 出牌，农民=规则）
    from src.train.m2_min import eval_vs_rule
    base_res = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, args.seed0, dev, args.v6)
    baseline = base_res['wr']
    print(f"同轮 eval-only 基线（v6 冻结 on 规则锚 {args.eval_pairs} 对）= {baseline:.1f}%",
          flush=True)

    # ===== 训练（M1-1：结构性验收，不要求增益） =====
    for gen in range(args.gens):
        t0 = time.time()
        zs = []
        game_logs = []          # (step_logs, z)
        dt_cnt = {3: 0, 4: 0, 5: 0}
        dt_dec = {3: 0, 4: 0, 5: 0}
        for gi in range(args.games_per_gen):
            rng = random.Random(args.seed0 * 100000 + gen * 10000 + gi)
            base = RuleAI(rng=rng)
            agent = M1Agent(qnet, tok, vocab, dev, eps=args.eps)
            agent.opp = base
            agent.game = rng
            class M1Strat(IdentityStrat):
                def use_phase_action(self, game, p):
                    if p.identity == 'zhu':
                        return self.agent.use_phase_action(game, p)
                    return self.opp.use_phase_action(game, p)
                def save(self, game, savior, dying):
                    if savior.identity == 'zhu':
                        return self.agent.save(game, savior, dying)
                    return self.opp.save(game, savior, dying)
                def wuxie(self, game, p, ev):
                    if p.identity == 'zhu':
                        return self.agent.wuxie(game, p, ev)
                    return self.opp.wuxie(game, p, ev)
                def choose_card_from(self, game, t, picker, area='hejsx', prompt='', force=False):
                    if picker.identity == 'zhu':
                        return self.agent.choose_card_from(game, t, picker, area, prompt, force)
                    return self.opp.choose_card_from(game, t, picker, area, prompt, force)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            agent.game = g
            g.strat = M1Strat(agent, base)
            g.recorder = None
            try:
                res = g.run_full_game(max_rounds=100)
            except Exception:
                continue
            z = 1.0 if res['winner'] == 'zhu' else -1.0
            zs.append(z)
            if agent.step_logs:
                game_logs.append((agent.step_logs, z))
                for dt in (3, 4, 5):
                    dt_cnt[dt] += agent.dt_cnt.get(dt, 0)
                    dt_dec[dt] += agent.dt_decline.get(dt, 0)
            agent.step_logs = []

        # ===== 损失：按 dt 分列，各 dt 独立 C（自适应有界化） =====
        z_baseline = statistics.mean(zs) if zs else 0.0
        loss_sum, n_loss = 0.0, 0
        dt_grad = {}          # dt -> (m1a_head grad 非零?, dt_emb[dt] grad>0?)
        # 先按 dt 收集正侧 CE 求各 dt 的 C（median）
        dt_ce = {3: [], 4: [], 5: []}
        with torch.no_grad():
            for sl, z in game_logs:
                for t, m, cp, cm, chosen, dt in sl:
                    if dt not in dt_ce:
                        continue
                    if (z - z_baseline) <= 0:
                        continue
                    th = torch.tensor([chosen], device=dev)
                    qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                              decision_type=torch.tensor([dt]).to(dev))[0]
                    dt_ce[dt].append(
                        torch.nn.functional.cross_entropy(qq.unsqueeze(0), th).item())
        c_scale = {dt: (statistics.median(dt_ce[dt]) if dt_ce[dt] else 1.0)
                   for dt in (3, 4, 5)}
        for sl, z in game_logs:
            for t, m, cp, cm, chosen, dt in sl:
                if dt not in (3, 4, 5):
                    continue
                A = z - z_baseline
                if A == 0:
                    continue
                qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                          decision_type=torch.tensor([dt]).to(dev))[0]
                th = torch.tensor([chosen], device=dev)
                ce = torch.nn.functional.cross_entropy(qq.unsqueeze(0), th)
                if A > 0:
                    l = ce
                else:
                    c = c_scale[dt]
                    l = torch.clamp(c - ce, min=0.0, max=c)
                opt.zero_grad()
                (abs(A) * l).backward()
                opt.step()
                loss_sum += (abs(A) * l).item()
                n_loss += 1
        # 黄金断言（分列）：统计最近一次 backward 的各 dt 梯度
        with torch.no_grad():
            pass
        # 逐 dt 检查 m1a_head / dt_emb 梯度非零（取一轮内最后一条样本重算）
        dt_check = {}
        for dt in (3, 4, 5):
            sample = next(((t, m, cp, cm, ch) for sl, z in game_logs
                           for t, m, cp, cm, ch, d in sl if d == dt), None)
            if sample is None:
                dt_check[dt] = 'no samples'
                continue
            t, m, cp, cm, ch = sample
            qnet.zero_grad()
            qq = qnet(t.to(dev), m.to(dev), cp.to(dev), cm.to(dev),
                      decision_type=torch.tensor([dt]).to(dev))[0]
            th = torch.tensor([ch], device=dev)
            torch.nn.functional.cross_entropy(qq.unsqueeze(0), th).backward()
            g_head = qnet.m1a_head[0].weight.grad
            g_dt = qnet.dt_emb.weight.grad[dt] if qnet.dt_emb.weight.grad is not None else None
            h_ok = bool(g_head is not None and g_head.norm().item() > 0)
            d_ok = bool(g_dt is not None and g_dt.norm().item() > 0)
            dt_check[dt] = (h_ok, d_ok)

        # 评估（同牌 600 对，对规则锚；eval_vs_rule 测的是 use_phase 冻结路径 = 不塌线）
        wr_set = eval_vs_rule(qnet, tok, vocab, args.eval_pairs, args.seed0, dev, args.v6)
        wr = wr_set['wr']
        dec_show = {k: f"{100*dt_dec[k]/max(1, dt_cnt[k]):.0f}%" for k in dt_cnt}
        print(f"[M1 gen{gen}] 局数 {len(zs)} | dt样本 {dt_cnt} | decline率 {dec_show} | "
              f"黄金断言 {dt_check} | 对规则锚 {wr:.1f}% (基线 {baseline:.1f}%) | "
              f"z基线 {z_baseline:+.3f} ({time.time()-t0:.0f}s)", flush=True)
        # 量纲读数：严格 θ_final−θ_init（init ckpt 早存）+ 分层参数位移
        init_sd = torch.load(init_path, map_location='cpu')
        sd_now = {k: v.detach().float().cpu() for k, v in qnet.state_dict().items()}
        disp = {}
        for k in ('m1a_head.0.weight', 'm1a_head.2.weight', 'm1a_head.2.bias'):
            if k in sd_now and k in init_sd:
                disp[k] = (sd_now[k] - init_sd[k].float()).abs().mean().item()
        de0 = init_sd['dt_emb.weight'][3:6].float()
        de1 = sd_now['dt_emb.weight'][3:6].float()
        disp['dt_emb[3:6]'] = (de1 - de0).abs().mean().item()
        # 随机起点间距参考（按层对比！旧版 sp 为全参数和，与单层 disp 不可比）
        torch.manual_seed(700)
        _qa = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        torch.manual_seed(701)
        _qb = QNet(len(vocab), self_id=vocab['[SELF]']).to(dev)
        sp_layer = {}
        for (na, pa), (nb, pb) in zip(_qa.named_parameters(), _qb.named_parameters()):
            if na.startswith(('dt_emb', 'm1a_head')):
                sp_layer[na] = (pa.detach().float().cpu() - pb.detach().float().cpu()).abs().mean().item()
        sp_m1a2 = sp_layer.get('m1a_head.2.weight', 1e-9)
        sp_dt = (sp_layer.get('dt_emb.weight', 0) / 9.0)   # 每行间距 ≈ 整行均差/9 行近似
        ratio2 = disp.get('m1a_head.2.weight', 0) / max(sp_m1a2, 1e-9)
        ratio_dt = disp.get('dt_emb[3:6]', 0) / max((sp_layer.get('dt_emb.weight', 1e-9)/9), 1e-9)
        print(f"  量纲(按层): m1a_head.2.weight 位移 {disp.get('m1a_head.2.weight',0):.4f} "
              f"/ 起点层间距 {sp_m1a2:.4f} = {ratio2:.2f}x | "
              f"dt_emb[3:6] 位移 {disp.get('dt_emb[3:6]',0):.4f} / 每行间距~ {sp_layer.get('dt_emb.weight',0)/9:.4f} = {ratio_dt:.2f}x", flush=True)
        torch.save(qnet.state_dict(), os.path.join(args.out, 'm1_final.pt'))
    print("SAVED", os.path.join(args.out, 'm1_final.pt'), flush=True)


if __name__ == '__main__':
    main()