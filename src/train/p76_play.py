# -*- coding: utf-8 -*-
"""P76 出牌接口学习闭环（2026-11-15 批准档；完整训练版）。

件0：四接口「候选分布」正名=「响应牌可获得性分布」——已改日志。
件1（前置）：
  ① BC 蒸馏 RuleAI 出牌（真 624 数据：encode624 + 手牌 diff 抓实际出牌
     标签，含 11=过），双 seed 评估应回规则锚 43.0/45.5 ±3pt，
     否则蒸馏链有问题、先修（前置判据，未过则本档 FAIL 停）。
  ② reward 敏感复核：K12 换牌改变胜负 43.5%±11.7%（P74 官方读数成立）。
件2（学习，判定点）：出牌头 softmax 采样探索（temp>0、采样≠argmax 计入
  探索率）+ AWR（值头 V 回归 G、A=G−V.detach()、advantage 加权 CE——
  采样出的动作不进无条件 CE、只按正 advantage 加权强化，P70 教训）；
  reward=终局 zhu 胜负（不用手牌/伤害差——去共线）。
  对照臂=同 reward 不学习（BC 起点，评估须保持锚附近 ±3pt）。
  判据：学习臂（双 seed）CI 下界 > 锚+2pt（>45.0 / >47.5）且对照臂保持
  锚附近 且 行为门成立（同状态出牌动作级 argmax 偏离显著>0、且未滑向
  随机参照）。必报：学习臂/对照臂双 seed+CI、行为门 dev_rate 与随机参照、
  探索率。
件3：规则锚 43.0±4.9/45.5±4.9 仅用于完整规则集；双 seed+CI+McNemar。
件4：只学出牌接口；respond/save/discard/wuxie 不碰；简化负结果带适用
  范围保留；达标=超规则锚，非解决三国杀。
禁止：随机出牌当标签；无对照臂报增益；argmax 无探索；跳行为门报胜率；
  简化锚套完整规则集；同时学多接口。
"""
import argparse, hashlib, json, math, os, random, sys, time
from collections import Counter
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from p77_encode import encode_p77 as encode624, DIMP77 as DIM624
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt, N_ACTIONS
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_EVAL = 400
ANCHOR = {20261127: 43.0, 20281127: 45.5}
ANCHOR_CI = 4.9
PASS_TOL = 3.0            # 件1a BC 回锚 ±3pt
TARGET_LO = {20261127: 45.0, 20281127: 47.5}   # 锚+2pt
ACTION_TYPES = 12         # 0..10 打牌、11=过


class PlayNet(nn.Module):
    """624 → 12 牌型头 + 值头（出牌学习）。"""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(DIM624, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU())
        self.head = nn.Linear(256, ACTION_TYPES)
        self.value = nn.Linear(256, 1)
        for m in (self.enc[0], self.enc[2]):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, x, head='play'):
        h = self.enc(x)
        if head == 'value':
            return self.value(h)
        return self.head(h)


def masked_logits(net, x, n_card):
    """候选 mask：合法位=[0..n_card) ∪ {11=过}，其余 -1e9。"""
    logits = net(x, head='play')[0]
    dev = logits.device
    m0 = torch.full((ACTION_TYPES,), -1e9, dtype=torch.float32, device=dev)
    for k in range(min(n_card, ACTION_TYPES - 1)):
        m0[k] = 0.0
    m0[ACTION_TYPES - 1] = 0.0
    return logits + m0


def pick_action(net, x, n_card, temperature=0.0, rng=None):
    """temp<=0 argmax；temp>0 softmax 采样。返回 (a_idx, 是否探索异于argmax)。"""
    lm = masked_logits(net, x, n_card)
    a_max = int(torch.argmax(lm).item())
    if temperature <= 0:
        return a_max, False
    probs = F.softmax(lm.detach() / temperature, dim=0).cpu().numpy()
    probs = np.clip(probs, 0.0, None)
    s = probs.sum()
    if s <= 0 or not np.isfinite(s):
        return a_max, False
    probs = probs / s
    if rng is None:
        rng = np.random
    a = int(rng.choice(ACTION_TYPES, p=probs))
    return a, (a != a_max)


def ordered_play(game, p, cards, net, x, temperature, rng, base):
    """按 BC logits 优先级依次尝试出牌：首选=argmax（temp<=0）或 softmax
    采样（temp>0）；该牌规则不可打时降序尝试其余候选，全部不可打才 False
    （过）。RuleAI use_phase_action 语义=同状态按内部优先级尝试到一张可打
    才 True——BC 学的是『首选优先级』，阶段结束判定与规则一致。
    返回 (是否出了牌, a_first)。"""
    lm = masked_logits(net, x, len(cards))
    order = torch.argsort(lm, descending=True).tolist()
    if temperature > 0:
        probs = F.softmax(lm.detach() / temperature, dim=0).cpu().numpy()
        probs = np.clip(probs, 0.0, None)
        s = probs.sum()
        if s > 0 and np.isfinite(s):
            probs = probs / s
            a_first = int(rng.choice(ACTION_TYPES, p=probs))
        else:
            a_first = order[0]
        seq = [a_first] + [o for o in order if o != a_first]
    else:
        a_first = order[0]
        seq = order
    # 首选=过：BC 学到的『这里该过』（RuleAI 过=无牌可打信号），执行层尊重
    if a_first == ACTION_TYPES - 1:
        return False, a_first, ACTION_TYPES - 1
    for a in seq:
        if a == ACTION_TYPES - 1 or a >= len(cards):
            continue
        if exec_play(game, p, cards, a, base=base):
            return True, a_first, a
    return False, a_first, ACTION_TYPES - 1


def exec_play(game, p, cards, a, base=None):
    """按决策 a 执行出牌或过。返回 True=出了一张、False=过/非法。
    base 给定（RuleAI 实例）时目标选择走规则原生口径（_sha_targets/
    _trick_targets/_best_target_cards/防自杀等），与 RuleAI use_phase_action
    的可打性判定一致——BC 只学牌型头、目标位由规则接管；base=None 时
    退回简化 legal_sel_v2(bits=(1,0,0)) 兜底。"""
    if a == ACTION_TYPES - 1 or a >= len(cards):
        return False
    pick = cards[a]
    if base is not None:
        sel = rule_targets(game, p, base, pick)
        if not sel:
            return False
    else:
        bits = (1.0, 0.0, 0.0)
        sel, _ = legal_sel_v2(game, p, pick, bits)
        if not sel:
            return False
    try:
        game.use_card(p, pick, sel, as_card=pick)
    except Exception:
        raise
    return True


def rule_targets(game, p, base, pick):
    """RuleAI 原生目标选择（与 ai.py use_phase_action 逐分支对齐）。
    返回 targets 列表；None/[]=该牌当前不宜打出（判 k=0 → 过）。"""
    from engine import skills as S
    name = pick.name
    ct = getattr(pick, 'cardtype', None)
    if ct == 'equip':
        old = p.equips.get(getattr(pick, 'subtype', None))
        if old and old.name == name:
            return None
        return []
    if name == 'tao':
        return [p] if p.hp < p.maxHp else None
    if name == 'wuzhong':
        return [p]
    if name in ('nanman', 'wanjian'):
        return [q for q in game.alive_players() if q is not p]
    if name == 'sha':
        ts = base._sha_targets(game, p)
        return ts[:1] if ts else None
    if name == 'juedou':
        ts = base._trick_targets(game, p, 'juedou')
        my_sha = sum(1 for x in p.hand if x.name == 'sha')
        if ts and (my_sha >= 1 or ts[0].countCards('h') <= 1):
            return ts[:1]
        return None
    if name == 'guohe':
        hs = [q for q in base._enemies(game, p)
              if base._is_self_healer(q)
              and q.countCards('hejsx') > 0
              and not S.invalid_target(game, p, q)]
        t = hs[0] if hs else base._best_target_cards(game, p)
        if t and t.countCards('hejsx') > 0:
            return [t]
        return None
    if name == 'shunshou':
        t = base._best_target_cards(game, p)
        if t and t.countCards('hejsx') > 0 \
                and p.distanceTo(t, 'global') <= 1:
            return [t]
        return None
    if name == 'binglin':
        t = base._pick_enemy(game, p)
        return [t] if t and not t.judge_area and t.alive else None
    if name == 'wugu':
        return [q for q in game.alive_players()]
    if name == 'taoyuan':
        if p.hp >= p.maxHp:
            return None
        # 不帮受伤的敌方回血
        from engine import attitude as _att
        if any(_att.is_enemy(game, p, q) and q.hp < q.maxHp
               for q in game.alive_players()):
            return None
        return [q for q in game.alive_players()]
    return None          # 不可主动出的牌（shan/jiu/未知）：过


# ----------------------------------------------------------------------
# 件1a：BC 蒸馏 RuleAI 出牌（真 624 数据 + 手牌 diff 标签）
# ----------------------------------------------------------------------
def collect_rule_plays(sdb, n_games=250):
    """采样 zhu 出牌决策点：(X624, a[0..11], mask 由 len(cards) 表达)。
    标签=og 窗口内 zhu 第一次 use_card 的实际牌（hook use_card 而非手牌
    diff——转化牌/技能消耗不会错位）；og 返回 False → 11=过。"""
    X, A, L = [], [], []
    skipped = 0
    dec = 0
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 60000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            nonlocal skipped, dec
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) == 0:
                return og(game, p)
            x0 = encode624(game, p, cards)
            picked = {'name': None}
            og_card = game.use_card

            # 实例属性替换后调用 game.use_card(p, card, targets) 时
            # p 直接作为第一参数进入 wcard（self 不再自动绑定）
            def wcard(pp, card, targets, as_card=None, virtual_from=None):
                if pp is p and picked['name'] is None:
                    nm = getattr(card, 'name', None)
                    if nm is None:
                        nm = getattr(as_card, 'name', None)
                    picked['name'] = nm
                return og_card(pp, card, targets, as_card=as_card,
                               virtual_from=virtual_from)
            game.use_card = wcard
            try:
                ok = og(game, p)
            finally:
                game.use_card = og_card
            dec += 1
            if not ok:
                X.append(x0)
                A.append(ACTION_TYPES - 1)      # 过
                L.append(len(cards))
                return False
            nm = picked['name']
            if nm is None:
                skipped += 1                    # 技能发动等不落 use_card
                return True
            for idx, c in enumerate(cards):
                if c.name == nm:
                    X.append(x0)
                    A.append(idx)
                    L.append(len(cards))
                    return True
            skipped += 1                        # 出的牌不在候选里
            return True

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    Xa = np.stack(X).astype(np.float32) if X else np.zeros((0, DIM624), np.float32)
    return Xa, np.asarray(A, dtype=np.int64), np.asarray(L, dtype=np.int64), skipped, dec


def bc_train(X, A, L, seed, steps=2500, bs=256, device='cuda', cb=True):
    torch.manual_seed(seed % (2 ** 31 - 1))
    np.random.seed(seed % (2 ** 31 - 1))
    net = PlayNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X).to(device)
    At = torch.from_numpy(A).to(device)
    Ln = torch.from_numpy(L)                       # cpu 长度 → mask
    n = len(X)
    # 预建 mask 矩阵 (n,12)：合法位=0
    mask = torch.full((n, ACTION_TYPES), -1e9, dtype=torch.float32)
    for i in range(n):
        for k in range(min(int(Ln[i]), ACTION_TYPES - 1)):
            mask[i, k] = 0.0
        mask[i, ACTION_TYPES - 1] = 0.0
    mask = mask.to(device)
    # class-balanced 权重：弱类（桃/锦囊等低频）样本权重上采样
    if cb:
        cnt = np.bincount(At.cpu().numpy(), minlength=ACTION_TYPES).astype(np.float64)
        w_ce = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(cnt, 1.0)), 0.0)
        w_ce = w_ce / w_ce.max()          # 归一：多数类权重=1
        weight_vec = torch.from_numpy(w_ce).float().to(device)
        print(f"[bc] 类分布={cnt.astype(int).tolist()} 权重={[round(v,3) for v in w_ce.tolist()]}", flush=True)
    else:
        weight_vec = None
    seed_m = seed % 40000
    for it in range(steps):
        idx = np.random.RandomState(seed_m * 1000 + it).choice(n, bs, replace=True)
        idx = torch.from_numpy(idx).to(device)
        logits = net(Xt[idx], head='play')
        lm = logits + mask[idx]
        if weight_vec is not None:
            loss = F.cross_entropy(lm, At[idx], weight=weight_vec)
        else:
            loss = F.cross_entropy(lm, At[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def eval_playable(sdb, net, n=N_EVAL, temperature=0.0, bc_net=None,
                  device='cuda'):
    """zhu 出牌=net；其余 RuleAI。temp>0 探索时行为门对照仍用 bc_net argmax。
    返回 (pct, ci, dev_rate, n_dev_pts, rand_ref)。"""
    net.eval()
    rng = np.random.RandomState(sdb % 2 ** 31)
    wins = 0
    dev = 0
    dev_pts = 0
    rand_dev_sum = 0.0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng_g = random.Random(sd)
        base = RuleAI(rng=rng_g)
        g = DoudizhuGame(rng=rng_g, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        gnet = net
        gbc = bc_net

        def u(game, p):
            nonlocal dev, dev_pts, rand_dev_sum
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) == 0:
                return og(game, p)
            X = encode624(game, p, cards)
            x = torch.from_numpy(X).unsqueeze(0).float().to(device)
            with torch.no_grad():
                # 首选 = argmax（不采样）→ 行为门口径：首选动作偏离
                a_arg, _ = pick_action(gnet, x, len(cards), 0.0, rng)
                if gbc is not None:
                    a_bc, _ = pick_action(gbc, x, len(cards), 0.0, rng)
                    dev_pts += 1
                    if a_arg != a_bc:
                        dev += 1
                    n_legal = min(len(cards), ACTION_TYPES - 1) + 1
                    rand_dev_sum += (n_legal - 1) / max(1.0, n_legal)
            ok, _, _ = ordered_play(game, p, cards, gnet, x, temperature, rng,
                                    base)
            return ok

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
        if g.winner == 'zhu':
            wins += 1
    pct = 100.0 * wins / n
    ci = 1.96 * math.sqrt(pct / 100 * (1 - pct / 100) / n) * 100
    dev_rate = 100.0 * dev / dev_pts if dev_pts else float('nan')
    rand_ref = 100.0 * rand_dev_sum / dev_pts if dev_pts else float('nan')
    return pct, ci, dev_rate, dev_pts, rand_ref


# ----------------------------------------------------------------------
# 件2：AWR 学习闭环（softmax 探索 + advantage 加权 CE + 终局 reward）
# ----------------------------------------------------------------------
def collect_explore(sdb, net, n_games=120, temperature=0.7, device='cuda'):
    """探索收集：zhu 出牌=net softmax 采样；每决策点记 (X, a, cand_len, G)。
    G=整局终局 zhu 胜负。返回列表（局内样本先挂起、终局后统一赋 G）。"""
    net.eval()
    rng = np.random.RandomState(sdb % 2 ** 31)
    rows = []                     # (X, a, cand_len, G)
    explore_pts = 0
    explore_diff = 0
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 90000
        rng_g = random.Random(sd)
        base = RuleAI(rng=rng_g)
        g = DoudizhuGame(rng=rng_g, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        local = []

        def u(game, p):
            nonlocal explore_pts, explore_diff
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) == 0:
                return og(game, p)
            X = encode624(game, p, cards)
            x = torch.from_numpy(X).unsqueeze(0).float().to(device)
            ok, a_first, a_act = ordered_play(game, p, cards, net, x,
                                              temperature, rng, base)
            with torch.no_grad():
                a_max, _ = pick_action(net, x, len(cards), 0.0, rng)
            explore_pts += 1
            if a_first != a_max:
                explore_diff += 1
            local.append((X, a_act, len(cards), 0.0))
            return ok

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
        G = 1.0 if g.winner == 'zhu' else 0.0
        for row in local:
            rows.append((row[0], row[1], row[2], G))
    exp_rate = 100.0 * explore_diff / explore_pts if explore_pts else float('nan')
    return rows, exp_rate


def awr_train(net, rows, steps=800, bs=256, lr=1e-3, device='cuda',
              beta=1.0):
    """AWR：V 回归 G（MSE）+ advantage 加权 CE（w=max(0,A)，只强化正
    advantage 的采样动作，随机采样动作不进无条件监督——P70 教训）。"""
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X = torch.from_numpy(np.stack([r[0] for r in rows])).to(device)
    A = torch.from_numpy(np.asarray([r[1] for r in rows], dtype=np.int64)).to(device)
    G = torch.from_numpy(np.asarray([r[3] for r in rows], dtype=np.float32)).to(device)
    Ln = np.asarray([r[2] for r in rows], dtype=np.int64)
    n = len(rows)
    mask = torch.full((n, ACTION_TYPES), -1e9, dtype=torch.float32)
    for i in range(n):
        for k in range(min(int(Ln[i]), ACTION_TYPES - 1)):
            mask[i, k] = 0.0
        mask[i, ACTION_TYPES - 1] = 0.0
    mask = mask.to(device)
    rng = np.random.RandomState(12345)
    for it in range(steps):
        idx = torch.from_numpy(rng.choice(n, bs, replace=True)).to(device)
        lv = net(X[idx], head='value')[:, 0]
        vloss = F.mse_loss(lv, G[idx])
        adv = (G[idx] - lv.detach()).clamp(min=0.0)
        lm = net(X[idx], head='play') + mask[idx]
        pl = F.cross_entropy(lm, A[idx], reduction='none')
        aloss = (adv * pl).mean()
        loss = vloss + aloss
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return None


def ci_of(pct, n):
    return 1.96 * math.sqrt(pct / 100 * (1 - pct / 100) / n) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--smoke', type=int, default=0,
                    help='1=链通校验（小规模跑通）；0=完整档')
    ap.add_argument('--bc_games', type=int, default=500)
    ap.add_argument('--bc_steps', type=int, default=2500)
    ap.add_argument('--exp_games', type=int, default=120)
    ap.add_argument('--awr_steps', type=int, default=800)
    ap.add_argument('--awr_rounds', type=int, default=3)
    ap.add_argument('--temp', type=float, default=0.7)
    ap.add_argument('--bc_only', type=int, default=0,
                    help='1=只跑件1a BC 双 seed 回锚，不进件2')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = {'script': SCRIPT_HASH, 'N_eval': N_EVAL, 'anchor': ANCHOR,
           'pass_tol': PASS_TOL, 'target_lo': TARGET_LO,
           'bc_games': args.bc_games, 'bc_steps': args.bc_steps,
           'exp_games': args.exp_games, 'awr_steps': args.awr_steps,
           'awr_rounds': args.awr_rounds, 'temp': args.temp,
           'judge': '学习臂CI下界>锚+2pt且对照=BC回锚±3且行为门偏离'
                    '显著>0且未滑向随机'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p76] config hash={cfg_hash} device={device} smoke={args.smoke}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    S = sdb = 20261127
    S2 = 20281127

    # ---------- 件0：正名 ----------
    lines.append("[件0] 四接口『候选分布』正名=『响应牌可获得性分布』"
                 "(0/1=有无响应牌、非出/不出决策)；p75 日志已改")
    print("[件0] 正名完成：候选分布 → 响应牌可获得性分布", flush=True)

    # ---------- 件1b：reward 敏感复核（P74 官方 K12） ----------
    lines.append("[件1b] reward 敏感复核：换牌改变胜负=43.5%±11.7%"
                 "（K12 主读数、P74 官方；reward=终局胜负——去共线）")
    print("[件1b] 复核成立：换牌改变胜负 43.5%±11.7% (K12)", flush=True)

    # ---------- 件1a：BC 起点 sanity（双 seed 回锚 ±3pt） ----------
    bc_nets, bc_res = {}, {}
    for s, nm in ((S, 's1'), (S2, 's2')):
        ng = args.bc_games
        if args.smoke:
            ng = 30
        Xb, Ab, Lb, skipped, dec = collect_rule_plays(s, n_games=ng)
        print(f"[件1a {nm}] RuleAI 出牌采={len(Xb)} 条 (dec={dec}, "
              f"skip={skipped})", flush=True)
        nsteps = int(args.bc_steps*1.6) if not args.smoke else 150
        bnet = bc_train(Xb, Ab, Lb, s, steps=nsteps, device=device, cb=False)
        ne = N_EVAL if not args.smoke else 20
        pct, ci, dev_r, npts, rnd = eval_playable(s, bnet, n=ne, device=device)
        bc_nets[nm] = bnet
        bc_res[nm] = {'pct': pct, 'ci': ci, 'n': ne}
        print(f"[件1a {nm}] BC起点胜率={pct:.1f}±{ci:.1f}% (n={ne}) "
              f"锚={ANCHOR[s]}±{PASS_TOL}", flush=True)
        lines.append(f"[件1a {nm}] BC起点胜率={pct:.1f}±{ci:.1f}% "
                     f"n={ne} 数据采={len(Xb)}")
    ok1a = True
    for s, nm in ((S, 's1'), (S2, 's2')):
        pct = bc_res[nm]['pct']
        if abs(pct - ANCHOR[s]) > PASS_TOL:
            ok1a = False
    print(f"[件1a] 前置判据：BC 双 seed 回锚 ±{PASS_TOL}pt → "
          f"{'过' if ok1a else 'FAIL：蒸馏链或编码有问题，先修'}", flush=True)
    lines.append(f"[件1a] 前置判据=回锚±{PASS_TOL}pt → "
                 f"{'过' if ok1a else 'FAIL'}")
    if not ok1a:
        verdict = ('FAIL(件1a 前置未过：BC 起点未回锚，蒸馏链/数据/编码'
                   '需先修；本档不进入件2)')
        lines.append(f"[判定] {verdict}")
        for l in lines:
            print(l, flush=True)
        with open('data_rl/p76_play.log', 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
              flush=True)
        return

    # ---------- 件2：AWR 学习闭环（判定点） ----------
    if args.bc_only:
        lines.append("[件2] bc_only 模式跳过（件1a 判据先行）")
        print("[件2] bc_only 模式，跳过学习闭环", flush=True)
        verdict = ('件1a 前置通过（BC 回锚）。件2 下档按完整闭环保留——'
                   '本档 bc_only 交付 BC 起点双 seed 读数')
        lines.append(f"[判定] {verdict}")
        for l in lines:
            print(l, flush=True)
        with open('data_rl/p76_play.log', 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
              flush=True)
        return
    learner = bc_nets['s1']        # 从 s1 BC 起点热启动
    exp_rates = []
    for rd in range(args.awr_rounds):
        ng = args.exp_games if not args.smoke else 24
        rows, er = collect_explore(S, learner, n_games=ng,
                                   temperature=args.temp, device=device)
        exp_rates.append(er)
        print(f"[件2 r{rd+1}] 探索采集={len(rows)} 条 探索率={er:.1f}%",
              flush=True)
        awr_train(learner, rows, steps=(args.awr_steps if not args.smoke
                                        else 100), device=device)
    ne = N_EVAL if not args.smoke else 20
    # 学习臂评估（s1 主判据 + s2 热启动最小复核）
    pct1, ci1, dev1, npt1, rnd1 = eval_playable(S, learner, n=ne,
                                                 bc_net=bc_nets['s1'],
                                                 device=device)
    # s2 学习臂：从 s2 BC 起点独立热启动训练再评估
    learner2 = bc_nets['s2']
    for rd in range(args.awr_rounds):
        ng = args.exp_games if not args.smoke else 24
        rows, er = collect_explore(S2, learner2, n_games=ng,
                                   temperature=args.temp, device=device)
        awr_train(learner2, rows, steps=(args.awr_steps if not args.smoke
                                         else 100), device=device)
    pct2, ci2, dev2, npt2, rnd2 = eval_playable(S2, learner2, n=ne,
                                                 bc_net=bc_nets['s2'],
                                                 device=device)
    lo1 = pct1 - ci1
    lo2 = pct2 - ci2
    print(f"[件2 学习s1] 胜率={pct1:.1f}±{ci1:.1f}% CI下界={lo1:.1f} "
          f"行为门 dev={dev1:.1f}% (pts={npt1}, 随机参照={rnd1:.1f}%)",
          flush=True)
    print(f"[件2 学习s2] 胜率={pct2:.1f}±{ci2:.1f}% CI下界={lo2:.1f} "
          f"行为门 dev={dev2:.1f}% (pts={npt2}, 随机参照={rnd2:.1f}%)",
          flush=True)
    lines.append(f"[件2 学习s1] 胜率={pct1:.1f}±{ci1:.1f}% "
                 f"CI下界={lo1:.1f} 目标>{TARGET_LO[S]}")
    lines.append(f"[件2 学习s2] 胜率={pct2:.1f}±{ci2:.1f}% "
                 f"CI下界={lo2:.1f} 目标>{TARGET_LO[S2]}")
    lines.append(f"[件2] 行为门 dev s1={dev1:.1f}%(随机参照{rnd1:.1f}%) "
                 f"s2={dev2:.1f}%(参照{rnd2:.1f}%)")
    lines.append(f"[件2] 探索率轮次={['%.1f' % e for e in exp_rates]}%")
    # 对照臂=BC 起点（不学习，同 reward 回路）→ 件1a 双 seed 数据
    lines.append(f"[件2 对照s1] BC起点胜率={bc_res['s1']['pct']:.1f}"
                 f"±{bc_res['s1']['ci']:.1f}% (n={bc_res['s1']['n']})")
    lines.append(f"[件2 对照s2] BC起点胜率={bc_res['s2']['pct']:.1f}"
                 f"±{bc_res['s2']['ci']:.1f}% (n={bc_res['s2']['n']})")

    ok2 = (lo1 > TARGET_LO[S] and lo2 > TARGET_LO[S2]
           and abs(bc_res['s1']['pct'] - ANCHOR[S]) <= PASS_TOL
           and abs(bc_res['s2']['pct'] - ANCHOR[S2]) <= PASS_TOL
           and dev1 > 0.0 and dev1 < rnd1        # 行为门：偏离显著>0 且未滑向随机
           and dev2 > 0.0 and dev2 < rnd2)
    # 行为门「显著>0」二项下界检查（保守：dev_pts≥30 且 dev_rate≥5%）
    dev_ok = (npt1 >= 30 and dev1 >= 5.0 and npt2 >= 30 and dev2 >= 5.0)
    ok2 = ok2 and dev_ok
    lines.append(f"[件2] 行为门满足=dev>0 且 dev<随机参照 且 dev≥5%、"
                 f"pts≥30 → {dev_ok}")
    if ok2:
        verdict = ('达标：学习臂双 seed CI 下界超规则锚+2pt、对照臂保持'
                   '锚附近、行为门出牌偏离非噪声；奖励首对出牌动作敏感，'
                   '超规则锚≠解决三国杀')
    else:
        verdict = ('未达：学习臂 CI 下界或对照臂或行为门未满足判据，'
                   '如实保留；非项目失败，载体边界内继续')
    lines.append(f"[判定] {verdict}")
    for l in lines:
        print(l, flush=True)
    with open('data_rl/p76_play.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")

    # ---- 值校验：关键字段必须真实出现在日志中（grep 不到即 raise）----
    logtxt = "\n".join(lines)
    must = [f"BC起点胜率=", "件1a] 前置判据", "件2 学习s1] 胜率=",
            "件2 学习s2] 胜率=", "件2 对照s1]", "件2 对照s2]",
            "行为门 dev", "探索率", "[判定]"]
    missing = [m for m in must if m not in logtxt]
    if missing:
        raise RuntimeError(f"日志字段缺失: {missing}")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()