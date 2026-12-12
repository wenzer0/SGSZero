# -*- coding: utf-8 -*-
"""P77 表示升级 + 回锚复验（2026-11-15 把关方批准；本令不跑件3 学习闭环）。

件0（责任澄清+保留项）：
  件1a FAIL 责任在把关方（判据未先验证 encode624 状态维），非执行失败。
  P76 R1 目标接管/R2 过语义/R3 标签 hook/R4 配比 = 真修复、全部保留。
  件0 正名完成、件1b reward 敏感 43.5%±11.7% 保留。
  FAIL 负结果适用范围："当前624表示不足以复现完整规则集RuleAI出牌"，
  非项目失败、非"AI退化"，带适用范围永久保留。

件1（表示升级，硬前置——件2 技术前提）：
  BC 层必须存在（softmax 采样 + AWR 梯度更新需要可微网络策略；
  RuleAI 是 if-else、无 logits、不能采样也不能更新）。
  原 feats_global_r 仅 8 维缺出牌判据状态。本档 p77_encode 补齐：
  ① sha_used_this_turn（本回合已出杀数）
  ② 已装备子类型（武器攻击范围 / 防具 four-horse 类型 / 马 ±1）
  ③ 距离关系（自己到每个敌人的 attack 距离，2 槽封顶）
  ④ 保留/战略过意图（攻击范围内敌人数、hejsx>0 可拆敌人数、
     决斗防自杀可用、可装装备可用）
  + 目标位特征 5→6 维（加"到目标攻击距离"）。
  DIM = 451 + 22 + 11×3×6 = 671（原 624）。
  必报：新增状态维清单、DIM 新值、BC 重训数据条数。

件2（回锚复验，判定点）：
  表示补齐后重训 BC，双 seed 验回锚 ±3pt（s1≈43.0, s2≈45.5）。
  判据：① 回锚达标(±3pt) 且 play-only 一致率>90% → 进件3（本令不跑，
  标注待执）；② 回锚 FAIL → 如实报"规则出牌不可由当前特征线性分离"、
  附 play-only 一致率上限与残余错误类型、带适用范围、不上报项目失败、
  不自造新状态维硬凑。
  必报：新表示下 BC 双 seed 胜率、play-only/all 一致率、残余错误分类。

件4（边界）：题目/载体不变；P76 件1a FAIL 适用范围保留；简化载体负
  结果保留；表示升级=把关方批准的新构型、非项目级转向。达标=超规则锚，
  非"解决三国杀AI"。
禁止：绕过 BC 直接做件2；无新状态维就报回锚达标；把表示层 FAIL 写成
  项目失败；跳回锚复验直接进件3；自造状态维硬凑。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter, defaultdict
from p77_encode import encode_p77 as encode, DIMP77 as DIM
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt, N_ACTIONS
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_EVAL = 400
N_BC_GAMES = 500
BC_STEPS = 4000
ANCHOR = {20261127: 43.0, 20281127: 45.5}
PASS_TOL = 3.0
GATE_PLAY_TARGET = 90.0
ACTION_TYPES = 12


class PlayNet(nn.Module):
    """671 → 12 牌型头 + 值头（P77 表示升级后的出牌网络）。"""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(DIM, 256), nn.ReLU(),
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
    logits = net(x, head='play')[0]
    dev = logits.device
    m0 = torch.full((ACTION_TYPES,), -1e9, dtype=torch.float32, device=dev)
    for k in range(min(n_card, ACTION_TYPES - 1)):
        m0[k] = 0.0
    m0[ACTION_TYPES - 1] = 0.0
    return logits + m0


def pick_action(net, x, n_card, temperature=0.0, rng=None):
    lm = masked_logits(net, x, n_card)
    a_max = int(torch.argmax(lm).item())
    if temperature <= 0:
        return a_max
    probs = F.softmax(lm / temperature, dim=0).numpy()
    probs = np.clip(probs, 0.0, None)
    s = probs.sum()
    if s <= 0 or not np.isfinite(s):
        return a_max
    probs = probs / s
    if rng is None:
        rng = np.random
    return int(rng.choice(ACTION_TYPES, p=probs))


def rule_targets(game, p, base, pick):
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
        from engine import attitude as _att
        if any(_att.is_enemy(game, p, q) and q.hp < q.maxHp
               for q in game.alive_players()):
            return None
        return [q for q in game.alive_players()]
    return None          # 不可主动出的牌（shan/jiu/未知）：过


def exec_play(game, p, cards, a, base=None):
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


def ordered_play(game, p, cards, net, x, temperature, rng, base):
    lm = masked_logits(net, x, len(cards))
    order = torch.argsort(lm, descending=True).tolist()
    a_first = order[0]
    if temperature > 0:
        probs = F.softmax(lm / temperature, dim=0).numpy()
        probs = np.clip(probs, 0.0, None)
        s = probs.sum()
        if s > 0 and np.isfinite(s):
            probs = probs / s
            a_first = int(rng.choice(ACTION_TYPES, p=probs))
        seq = [a_first] + [o for o in order if o != a_first]
    else:
        seq = order
    if a_first == ACTION_TYPES - 1:
        return False, a_first, ACTION_TYPES - 1
    for a in seq:
        if a == ACTION_TYPES - 1 or a >= len(cards):
            continue
        if exec_play(game, p, cards, a, base=base):
            return True, a_first, a
    return False, a_first, ACTION_TYPES - 1


# ----------------------------------------------------------------------
# 件1：表示升级数据采集（encode_p77 + use_card hook 标签）
# ----------------------------------------------------------------------
def collect_rule_plays(sdb, n_games=N_BC_GAMES):
    X, A, L = [], [], []
    skipped = dec = 0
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
            x0 = encode(game, p, cards)
            picked = {'name': None}
            og_card = game.use_card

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
                A.append(ACTION_TYPES - 1)
                L.append(len(cards))
                return False
            nm = picked['name']
            if nm is None:
                skipped += 1
                return True
            for idx, c in enumerate(cards):
                if c.name == nm:
                    X.append(x0)
                    A.append(idx)
                    L.append(len(cards))
                    return True
            skipped += 1
            return True

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    Xa = np.stack(X).astype(np.float32) if X else np.zeros((0, DIM), np.float32)
    return Xa, np.asarray(A, dtype=np.int64), np.asarray(L, dtype=np.int64), skipped, dec


def bc_train(X, A, L, seed, steps=BC_STEPS, bs=256, device='cuda'):
    torch.manual_seed(seed % (2 ** 31 - 1))
    np.random.seed(seed % (2 ** 31 - 1))
    net = PlayNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X).to(device)
    At = torch.from_numpy(A).to(device)
    Ln = torch.from_numpy(L)
    n = len(X)
    mask = torch.full((n, ACTION_TYPES), -1e9, dtype=torch.float32)
    for i in range(n):
        for k in range(min(int(Ln[i]), ACTION_TYPES - 1)):
            mask[i, k] = 0.0
        mask[i, ACTION_TYPES - 1] = 0.0
    mask = mask.to(device)
    cnt = np.bincount(At.cpu().numpy(), minlength=ACTION_TYPES).astype(np.float64)
    seed_m = seed % 40000
    for it in range(steps):
        idx = np.random.RandomState(seed_m * 1000 + it).choice(n, bs, replace=True)
        idx = torch.from_numpy(idx).to(device)
        lm = net(Xt[idx], head='play') + mask[idx]
        loss = F.cross_entropy(lm, At[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, cnt


def eval_playable(sdb, net, n=N_EVAL, device='cuda'):
    wins = 0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) == 0:
                return og(game, p)
            X = encode(game, p, cards)
            x = torch.from_numpy(X).unsqueeze(0).float().to(device)
            with torch.no_grad():
                ok, _, _ = ordered_play(game, p, cards, net, x, 0.0,
                                        np.random.RandomState(1), base)
            return ok

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
        if g.winner == 'zhu':
            wins += 1
    pct = 100.0 * wins / n
    ci = 1.96 * math.sqrt(pct / 100 * (1 - pct / 100) / n) * 100
    return pct, ci


# ----------------------------------------------------------------------
# 件2：行为门 + 残余错误分类（同状态对齐、非 zip）
# ----------------------------------------------------------------------
def behavior_gate(sdb, net, n=100, device='cuda'):
    """同点一致率（BC argmax vs RuleAI 实际动作，target seat 对齐）。
    返回 {all_rate, play_rate, n_pts, n_play, cf:混淆表}。"""
    cf = Counter()
    npts = play_pts = agree_all = agree_play = 0
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def u(game, p):
            nonlocal npts, play_pts, agree_all, agree_play
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) == 0:
                return og(game, p)
            X0 = encode(game, p, cards)
            x = torch.from_numpy(X0).unsqueeze(0).float().to(device)
            with torch.no_grad():
                a_bc = pick_action(net, x, len(cards), 0.0)
            picked = {'name': None}
            og_card = game.use_card

            def wcard(pp, card, targets, as_card=None, virtual_from=None):
                if pp is p and picked['name'] is None:
                    nm = getattr(card, 'name', None) or getattr(as_card, 'name', None)
                    picked['name'] = nm
                return og_card(pp, card, targets, as_card=as_card,
                               virtual_from=virtual_from)
            game.use_card = wcard
            try:
                ok = og(game, p)
            finally:
                game.use_card = og_card
            npts += 1
            bc_nm = 'pass' if a_bc >= len(cards) else cards[a_bc].name
            if not ok:
                cf[('pass', bc_nm)] += 1
                if a_bc == ACTION_TYPES - 1:
                    agree_all += 1
                return False
            nm = picked['name']
            if nm is None:
                return True
            for idx, c in enumerate(cards):
                if c.name == nm:
                    play_pts += 1
                    cf[(nm, bc_nm)] += 1
                    if a_bc == idx and a_bc < len(cards):
                        agree_all += 1
                        agree_play += 1
                    return True
            return True

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    return {'all_rate': 100.0 * agree_all / max(1, npts),
            'play_rate': 100.0 * agree_play / max(1, play_pts),
            'n_pts': npts, 'n_play': play_pts, 'cf': cf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = {'script': SCRIPT_HASH, 'N_eval': N_EVAL, 'N_bc': N_BC_GAMES,
           'bc_steps': BC_STEPS, 'DIM': DIM, 'anchor': ANCHOR,
           'pass_tol': PASS_TOL, 'gate_play_target': GATE_PLAY_TARGET,
           'judge': '件2 回锚±3pt 且 play-only>90% → 进件3；否则如实报'
                    '线性不可分'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p77] config hash={cfg_hash} device={device} DIM={DIM}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()

    # ---------- 件0：责任澄清 + 保留项 ----------
    lines.append("[件0] P76 件1a FAIL 责任在把关方（判据未先验证 encode624 "
                 "状态维），非执行失败；P76 R1 目标接管/R2 过语义/R3 标签 "
                 "hook/R4 配比=真修复全部保留；件0 正名、件1b reward 敏感 "
                 "43.5%±11.7% 保留；FAIL 负结果适用范围='624 表示不足以复现"
                 "完整规则集 RuleAI 出牌'，非项目失败")
    print("[件0] 责任澄清+保留项已记录", flush=True)

    # ---------- 件1：表示升级 ----------
    lines.append("[件1 表示升级] feats_global_r 8→22：")
    lines.append("  ① sha_used_this_turn(本回合已出杀数,1)")
    lines.append("  ② 装备子类型：武器攻击范围(0=无)+防具one-hot4"
                 "(八卦/仁王/藤甲/白银)+马one-hot2(+1/-1)")
    lines.append("  ③ 距离：到每敌人 attack 距离(2槽封顶)")
    lines.append("  ④ 保留/战略过：攻击范围内敌人数、hejsx>0可拆敌人数、"
                 "决斗防自杀可用、可装装备可用")
    lines.append(f"  目标位 5→6 维（合法/hp/maxHp/seat/手牌/到目标攻击距离）")
    lines.append(f"[件1] DIM 新值 = 451 + 22 + 11×3×6 = {DIM}（原 624）")
    print(f"[件1] 表示升级完成 DIM={DIM}", flush=True)

    # ---------- 件2：回锚复验（判定点） ----------
    bc_nets, res = {}, {}
    for s, nm in ((20261127, 's1'), (20281127, 's2')):
        Xb, Ab, Lb, skipped, dec = collect_rule_plays(s, n_games=N_BC_GAMES)
        print(f"[件2 {nm}] 新表示采={len(Xb)} 条 (dec={dec}, skip={skipped})",
              flush=True)
        net, cnt = bc_train(Xb, Ab, Lb, s, steps=BC_STEPS, device=device)
        pct, ci = eval_playable(s, net, n=N_EVAL, device=device)
        gate = behavior_gate(s, net, n=100, device=device)
        bc_nets[nm] = net
        res[nm] = {'pct': pct, 'ci': ci, 'n': N_EVAL, 'data': len(Xb),
                   'gate': gate, 'dist': cnt}
        print(f"[件2 {nm}] BC胜率={pct:.1f}±{ci:.1f}% 锚={ANCHOR[s]}\n"
              f"  行为门 all={gate['all_rate']:.1f}% "
              f"play-only={gate['play_rate']:.1f}% "
              f"(pts={gate['n_pts']}, play={gate['n_play']})", flush=True)
        lines.append(f"[件2 {nm}] BC胜率={pct:.1f}±{ci:.1f}% n={N_EVAL} "
                     f"数据={len(Xb)}")
        lines.append(f"[件2 {nm}] 行为门 all={gate['all_rate']:.1f}% "
                     f"play-only={gate['play_rate']:.1f}% "
                     f"(pts={gate['n_pts']}/{gate['n_play']})")

    ok_s1 = abs(res['s1']['pct'] - ANCHOR[20261127]) <= PASS_TOL
    ok_s2 = abs(res['s2']['pct'] - ANCHOR[20281127]) <= PASS_TOL
    ok_gate = all(res[nm]['gate']['play_rate'] > GATE_PLAY_TARGET
                  for nm in ('s1', 's2'))
    ok = ok_s1 and ok_s2 and ok_gate

    # 残余错误分类：每 seed 混淆表 top 小区（rule→bc）
    for nm in ('s1', 's2'):
        cf = res[nm]['gate']['cf']
        tot = sum(cf.values())
        top = cf.most_common(8)
        lines.append(f"[件2 {nm} 残余错误分类] (rule实际→BC首选) 共{tot}点：")
        for (r, b), v in top:
            tag = '一致' if r == b else '偏离'
            lines.append(f"    {r}→{b}: {v} ({100.0*v/tot:.1f}%) {tag}")
    lines.append(f"[件2] 判据：回锚±{PASS_TOL}pt（s1{'过' if ok_s1 else 'FAIL'}, "
                 f"s2{'过' if ok_s2 else 'FAIL'}）且 play-only>90%("
                 f"{'过' if ok_gate else 'FAIL'}) → "
                 f"{'进件3（本令不跑，待下一令）' if ok else 'FAIL'}")

    if ok:
        verdict = ('件2 回锚达标（双 seed ±3pt 且 play-only>90%）：'
                   '新表示已足够复现 RuleAI 出牌，BC 层可作为学习起点；'
                   '件3（softmax 探索 + AWR 学习闭环）待把关方下一令启动')
    else:
        verdict = ('件2 回锚 FAIL：如实报『规则出牌在当前特征下未达线性分离'
                   '复现』，附 play-only 一致率上限与残余错误类型；'
                   '带适用范围、非项目失败；不自造新状态维硬凑')
    lines.append(f"[判定] {verdict}")
    for l in lines:
        print(l, flush=True)
    with open('data_rl/p77_mixed.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    # 值校验
    logtxt = "\n".join(lines)
    must = ["[件1] DIM 新值", "[件2 s1] BC胜率", "[件2 s2] BC胜率",
            "残余错误分类", "[件2] 判据", "[判定]"]
    missing = [m for m in must if m not in logtxt]
    if missing:
        raise RuntimeError(f"日志字段缺失: {missing}")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()