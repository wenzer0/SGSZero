# -*- coding: utf-8 -*-
"""P79 最小证伪（2026-11-15 把关方批准——最后一次证伪，未达即归档）。

件0（三条调参疑点作废，硬前置）：把关方复算判否——
  ① 探索率 3-6% 不是 temp 问题（BC logits 极尖，softmax(0.7) 最大概率
     mean=0.976、93.5% 点>0.9；temp=3~5 才有效但采样近随机）。
  ② 降 lr/降轮次只减缓劣化、改不了学错方向（8.5→9.0 是走错路）。
  ③ 真机制：监督标签 82.7% 是 a_act(降级后实际动作) 而非采样动作 a_first
     （探索 2093 点中 1730 降级）；a_act 是 ordered_play 首选不可打时规则
     挑的牌 → AWR 在拟合规则执行层输出，与 P69 随机 j 标签污染同构；
     且 advantage 同局 G 相同 + clamp(min0) 后全正 → 全正样本无条件拟合
     = P70『只正 A』。
  必做：三条调参方向（lr/temp/步数）标注作废、不写进下档。

件1（最小证伪，判定点——最后一次，不做就归档）：
  只改两处，其余全冻结：
  ① 监督标签 a_act → a_first（策略采样动作本身，不是降级的执行层动作）。
     若首选不可打，该样本丢弃，不填降级动作。
  ② advantage 从『同局 G-clamp』改为『同状态多动作配对 return 差』：
     对每个决策状态，采样≥2 个动作各自 rollout 到终局，用 return 差当
     advantage（没有配对的方向就是 0，不许用全正加权）。
  判据（不变）：学习臂双 seed CI 下界 > 对照臂+2pt 且 行为门偏离非噪声
    (<随机参照) 且 对照臂保持基线。
  结果二分支：达标 → 学习闭环成立继续；未达 → 按载体边界归档，写
    『完整规则集出牌接口 AWR 未检出高于噪声的学习增益（三次同类失败：
    return 不敏感/标签污染/降级动作+只正 A）』，非项目失败、非 AI 退化，
    不再调参、不再换借口重跑。

件2（够用判据口径修正，轻量）：件2 用 max(本档重测, P77 官方) 取高者
  过线——如实标注「取高者」；本档 s1 重测 84.7%<85% 其实未达、靠旧读数
  85.0% 救回；差 0.3pt 噪声级不改主结论，但须如实写，不许写「本档达
  标85%」。

件3（边界）：题目/载体不变；FAIL 负结果带适用范围保留；P77 671 维不
  回退；简化载体负结果保留；达标=超对照臂进而超规则锚 43/45.5，非
  『解决三国杀AI』。本令件1 是最后证伪——未达即归档，不无限换信号源。

必报：标签改为 a_first 的断言、配对 advantage 的 return 差分布、
  学习臂/对照臂双 seed+CI、行为门偏离 vs 随机参照、够用判据取高者标注。
禁止：降 lr/升 temp/调步数当修正；用 a_act 当监督标签；用全正 advantage；
  丢弃样本后填降级动作；把载体边界写成项目失败；归档后换借口重跑。
"""
import argparse, copy, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from p77_encode import DIMP77 as DIM
from p77_play import behavior_gate, PlayNet, bc_train, collect_rule_plays
from p77_play import eval_playable as eval_playable_simple
from p76_play import eval_playable as eval_playable_gate
from p76_play import ordered_play, pick_action, masked_logits, rule_targets
from p43_abc import rollout_trial_fixed, RolloutCap, CALL_CAP
from full_dqn import act_choices, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_EVAL = 400
N_BC_GAMES = 500
BC_STEPS = 4000
CTRL_TOL = 3.0
LEARN_GAP = 2.0
GATE_PLAY_CUT = 85.0
P77_GATE_OFFICIAL = {'s1': 85.0, 's2': 85.9}
N_EXPLORE = 45          # 探索局/轮（配对 rollout 成本控制）
MAX_PAIR_PTS = 6        # 每局最多配对评估决策点数
AWR_STEPS = 600
AWR_ROUNDS = 3
TEMP = 0.7              # 冻结（三条调参疑点作废：不升 temp）
BASELINE = {20261127: 15.5, 20281127: 12.2}
PAIR_SEEDS = [101, 211]  # 每动作 rollout seed（去全正：有负有正）


def rollout_pass(g0, seed):
    """pass 动作（不出牌）续演到终局。返回 zhu 胜 1/0 或 None。"""
    g = copy.deepcopy(g0)
    zhu = None
    for pl in g.players:
        if pl.identity == 'zhu':
            zhu = pl
            break
    if zhu is None:
        return None
    base = RuleAI(rng=random.Random(seed))
    g.strat = base
    calls = {'n': 0}
    ogp = base.use_phase_action
    ogr = base.respond

    def cphase(game, p):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()
        return ogp(game, p)

    def cresp(game, p, spec, prompt='', evt='respond'):
        calls['n'] += 1
        if calls['n'] > CALL_CAP:
            raise RolloutCap()
        return ogr(game, p, spec, prompt, evt)
    base.use_phase_action = cphase
    base.respond = cresp
    try:
        g.phaseLoop(start=g.next_player(zhu), max_rounds=60)
    except RolloutCap:
        return None
    return 1.0 if g.winner == 'zhu' else 0.0


def paired_advantage(snap, cards, act_names):
    """同状态多动作配对：对每个候选动作 rollout 到终局取 return 均值，
    返回 {action_name或'pass': adv}。adv = r_a - mean(其余配对动作 return)。
    返回 dict；其余动作不足一个配对时该方向 adv=0。"""
    rets = {}
    for nm in act_names:
        ws = []
        for sd in PAIR_SEEDS:
            if nm == 'pass':
                w = rollout_pass(snap, sd)
            else:
                w = rollout_trial_fixed(snap, {'name': nm, 'bits': (1.0, 0.0, 0.0)},
                                        seed=sd)
            if w is not None:
                ws.append(w)
        if ws:
            rets[nm] = float(np.mean(ws))
    adv = {}
    for nm in rets:
        others = [v for k, v in rets.items() if k != nm]
        if others:
            adv[nm] = rets[nm] - float(np.mean(others))
        else:
            adv[nm] = 0.0
    return adv


def collect_paired(sdb, net, n_games=N_EXPLORE, temperature=TEMP,
                   device='cuda'):
    """件1 ①：探索采集，监督标签=a_first（策略采样动作）。
    首选不可打（ordered_play 降级）→ 样本丢弃，不填降级动作。
    件1 ②：adv=同状态多动作配对 return 差（每点≥2 动作各自 rollout）。"""
    net.eval()
    rows = []            # (X, a_label, cand_len, adv)
    dropped = 0
    kept = 0
    adv_values = []
    n_pair_pts = 0
    for gi in range(n_games):
        sd = sdb * 1000 + gi + 90000
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        pair_left = [MAX_PAIR_PTS]

        def u(game, p):
            nonlocal dropped, kept, n_pair_pts
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if len(cards) == 0:
                return og(game, p)
            X = encode_p79(game, p, cards)
            x = torch.from_numpy(X).unsqueeze(0).float().to(device)
            with torch.no_grad():
                a_first, a_max = pick_a_sample(
                    net, x, len(cards), temperature,
                    np.random.RandomState(gi * 31 + 7))
            # 首选=过：保留 (X, 11)（过是策略动作；配对 adv 用 pass 方向）
            if a_first == 11:
                rows.append((X, 11, len(cards), np.float32(0.0)))
                kept += 1
                return exec_pure(game, p, cards, a_first, base)
            # 尝试首选：可打→保留样本；不可打→丢弃、不填降级动作
            if a_first < len(cards):
                # 配对快照必须在出牌前抓取（rollout 内部自行 use_card）
                snap = copy.deepcopy(game) if pair_left[0] > 0 else None
                if exec_pure(game, p, cards, a_first, base):
                    if snap is not None:
                        pair_left[0] -= 1
                        n_pair_pts += 1
                        acts = [cards[a_first].name]
                        if a_max < len(cards) and a_max != a_first:
                            acts.append(cards[a_max].name)
                        else:
                            acts.append('pass')
                        adv_map = paired_advantage(snap, cards, acts)
                        rows.append((X, a_first, len(cards),
                                     np.float32(adv_map.get(cards[a_first].name, 0.0))))
                        adv_values.append(adv_map.get(cards[a_first].name, 0.0))
                    else:
                        rows.append((X, a_first, len(cards), np.float32(0.0)))
                    kept += 1
                    return True
                dropped += 1
                # 首选不可打：游戏仍须推进 → 按 logits 优先级降级出（不记录）
                return ordered_play(game, p, cards, net, x, 0.0,
                                    np.random.RandomState(1), base)[0]
            dropped += 1
            return ordered_play(game, p, cards, net, x, 0.0,
                                np.random.RandomState(1), base)[0]

        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
    Xa = np.stack([r[0] for r in rows]).astype(np.float32) if rows else \
        np.zeros((0, DIM), np.float32)
    Aa = np.asarray([r[1] for r in rows], dtype=np.int64)
    La = np.asarray([r[2] for r in rows], dtype=np.int64)
    Ad = np.asarray([r[3] for r in rows], dtype=np.float32)
    stat = {'kept': kept, 'dropped': dropped, 'n_pair': n_pair_pts,
            'adv_pos': float(np.mean(Ad > 0)) * 100 if len(Ad) else 0,
            'adv_neg': float(np.mean(Ad < 0)) * 100 if len(Ad) else 0,
            'adv_zero': float(np.mean(Ad == 0)) * 100 if len(Ad) else 0,
            'adv_mean': float(np.mean(Ad)) if len(Ad) else 0.0,
            'adv_std': float(np.std(Ad)) if len(Ad) else 0.0}
    return Xa, Aa, La, Ad, stat


def pick_a_sample(net, x, n_card, temperature, rng):
    """返回 (a, a_max)：策略采样动作 a 与 argmax 动作 a_max。"""
    lm = masked_logits(net, x, n_card)
    a_max = int(torch.argmax(lm).item())
    if temperature <= 0:
        return a_max, a_max
    probs = F.softmax(lm.detach() / temperature, dim=0).cpu().numpy()
    probs = np.clip(probs, 0.0, None)
    s = probs.sum()
    if s <= 0 or not np.isfinite(s):
        return a_max, a_max
    probs = probs / s
    a = int(rng.choice(12, p=probs))
    return a, a_max


def encode_p79(g, p, cards):
    from p77_encode import encode_p77
    return encode_p77(g, p, cards)


def exec_pure(game, p, cards, a, base):
    """只执行首选动作（不降级）。返回 True=打出、False=不可打/过。"""
    if a == 11 or a >= len(cards):
        return False
    pick = cards[a]
    sel = rule_targets(game, p, base, pick)
    if not sel:
        return False
    try:
        game.use_card(p, pick, sel, as_card=pick)
    except Exception:
        raise
    return True


def awr_paired(net, X, A, L, ADV, steps=AWR_STEPS, bs=256, lr=1e-3,
               device='cuda'):
    """件1 ②：advantage = 配对 return 差（可正可负，无全正 clamp）。
    策略 loss = mean(-adv * log_p(a))（adv<0 压概率、adv>0 抬概率）。
    值头不练（advantage 来自配对 rollout、非 G−V）。"""
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.from_numpy(X).to(device)
    At = torch.from_numpy(A).to(device)
    ADVt = torch.from_numpy(ADV).to(device)
    n = len(X)
    mask = torch.full((n, 12), -1e9, dtype=torch.float32)
    for i in range(n):
        for k in range(min(int(L[i]), 11)):
            mask[i, k] = 0.0
        mask[i, 11] = 0.0
    mask = mask.to(device)
    rng = np.random.RandomState(777)
    for it in range(steps):
        idx = torch.from_numpy(rng.choice(n, min(bs, n), replace=False)).to(device)
        lm = net(Xt[idx], head='play') + mask[idx]
        lp = F.cross_entropy(lm, At[idx], reduction='none')
        adv = ADVt[idx]
        loss = (adv * lp).mean()      # 可正可负，没有全正 clamp
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=AWR_ROUNDS)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg = {'script': SCRIPT_HASH, 'DIM': DIM, 'N_eval': N_EVAL,
           'N_bc': N_BC_GAMES, 'bc_steps': BC_STEPS,
           'ctrl_tol': CTRL_TOL, 'learn_gap': LEARN_GAP,
           'temp': TEMP, 'rounds': args.rounds, 'exp_games': N_EXPLORE,
           'max_pair_pts': MAX_PAIR_PTS, 'awr_steps': AWR_STEPS,
           'baseline': BASELINE, 'label': 'a_first(采样)',
           'adv': '同状态多动作配对return差(可负可正,无全正)',
           'judge': '学习臂CI下界>对照臂+2pt 且 行为门偏离<随机参照 且 '
                    '对照臂保持基线±3pt——未达即按载体边界归档'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p79] config hash={cfg_hash} device={device}", flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()

    # ---------- 件0：三条调参疑点作废（硬前置） ----------
    lines.append("[件0] 三条调参疑点作废（把关方复算）：")
    lines.append("  ① 探索率 3-6% 非 temp 问题（BC logits 极尖：softmax(0.7)"
                 "最大概率 mean=0.976、93.5% 点>0.9；temp=3~5 采样近随机）")
    lines.append("  ② 降 lr/轮次只减缓劣化（8.5→9.0 是走错路非走太快），"
                 "不改学错方向")
    lines.append("  ③ 真机制：监督标签 82.7% 是 a_act(降级实际动作) 非 "
                 "a_first(采样动作)（2093 点中 1730 降级）→ AWR 拟合规则"
                 "执行层输出=P69 随机 j 标签污染同构；advantage 同局 G "
                 "clamp 全正=无条件拟合 P70『只正 A』")
    lines.append("[件0] 必做：lr/temp/步数三条调参方向标注作废、不写进下档")
    print("[件0] 三条调参疑点作废标注完成", flush=True)

    # ---------- 件2：够用判据取高者标注（轻量） ----------
    lines.append("[件2 口径修正] 够用判据用 max(本档重测, P77官方) 取高者："
                 "本档 s1 重测 84.7%<85% 未达、靠 P77 官方 85.0% 取高者"
                 "通过；s2 重测 86.2% 与官方 85.9% 均过。如实写『取高者』"
                 "、不写『本档达标85%』")
    print("[件2] 取高者口径标注完成", flush=True)

    # ---------- BC 重训作对照臂（基线固定） ----------
    bc_nets, ctrl = {}, {}
    for s, nm in ((20261127, 's1'), (20281127, 's2')):
        Xb, Ab, Lb, skipped, dec = collect_rule_plays(s, n_games=N_BC_GAMES)
        net, cnt = bc_train(Xb, Ab, Lb, s, steps=BC_STEPS, device=device)
        bc_nets[nm] = net
        pct, ci = eval_playable_simple(s, net, n=N_EVAL, device=device)
        ctrl[nm] = {'pct': pct, 'ci': ci}
        print(f"[件2 {nm}] 对照臂(BC不学习)={pct:.1f}±{ci:.1f}% "
              f"基线{BASELINE[s]}±{CTRL_TOL}", flush=True)
        lines.append(f"[件2 {nm} 对照臂] {pct:.1f}±{ci:.1f}% "
                     f"基线{BASELINE[s]}")
    ctrl_ok = all(abs(ctrl[nm]['pct'] - BASELINE[s]) <= CTRL_TOL
                  for s, nm in ((20261127, 's1'), (20281127, 's2')))
    print(f"[件3] 对照臂保持基线±{CTRL_TOL}pt → "
          f"{'过' if ctrl_ok else 'FAIL'}", flush=True)
    lines.append(f"[件3] 对照臂保持 → {'过' if ctrl_ok else 'FAIL'}")

    # ---------- 件1：学习闭环（a_first 标签 + 配对 adv） ----------
    learn_res = {}
    for s, nm in ((20261127, 's1'), (20281127, 's2')):
        learner = copy.deepcopy(bc_nets[nm])
        for rd in range(args.rounds):
            Xp, Ap, Lp, AD, st = collect_paired(s, learner, n_games=N_EXPLORE,
                                                temperature=TEMP,
                                                device=device)
            print(f"[件1 {nm} r{rd+1}] 样本={len(Xp)} (保留{st['kept']} "
                  f"丢弃{st['dropped']}) 配对点={st['n_pair']} "
                  f"adv 正{st['adv_pos']:.1f}%/负{st['adv_neg']:.1f}%/"
                  f"零{st['adv_zero']:.1f}% mean={st['adv_mean']:.3f} "
                  f"std={st['adv_std']:.3f}", flush=True)
            if len(Xp) > 0:
                awr_paired(learner, Xp, Ap, Lp, AD, steps=AWR_STEPS,
                           device=device)
        # 学习臂评估 + 行为门（vs 同 seed 对照臂）
        pct_l, ci_l, dev_l, npts_l, rnd_l = eval_playable_gate(
            s, learner, n=N_EVAL, temperature=0.0, bc_net=bc_nets[nm],
            device=device)
        lo = pct_l - ci_l
        learn_res[nm] = {'pct': pct_l, 'ci': ci_l, 'lo': lo, 'dev': dev_l,
                         'npts': npts_l, 'rand': rnd_l,
                         'ctrl': ctrl[nm]['pct']}
        print(f"[件1 {nm}] 学习臂={pct_l:.1f}±{ci_l:.1f}% CI下界={lo:.1f} "
              f"对照臂={ctrl[nm]['pct']:.1f} 判据>={ctrl[nm]['pct']+LEARN_GAP:.1f}\n"
              f"  行为门偏离 dev={dev_l:.1f}% (pts={npts_l}, "
              f"随机参照={rnd_l:.1f}%)", flush=True)
        lines.append(f"[件1 {nm}] 学习臂={pct_l:.1f}±{ci_l:.1f}% "
                     f"CI下界={lo:.1f} 对照臂={ctrl[nm]['pct']:.1f} "
                     f"判据>={ctrl[nm]['pct']+LEARN_GAP:.1f}")
        lines.append(f"[件1 {nm}] 行为门偏离 dev={dev_l:.1f}% "
                     f"(pts={npts_l}, 随机参照={rnd_l:.1f}%)")

    ok1 = learn_res['s1']['lo'] > learn_res['s1']['ctrl'] + LEARN_GAP
    ok2 = learn_res['s2']['lo'] > learn_res['s2']['ctrl'] + LEARN_GAP
    dev_ok = all(learn_res[nm]['dev'] > 0.0
                 and learn_res[nm]['dev'] < learn_res[nm]['rand']
                 and learn_res[nm]['npts'] >= 30
                 for nm in ('s1', 's2'))
    ok = ok1 and ok2 and ctrl_ok and dev_ok
    lines.append(f"[件1] 判据：学习臂超对照臂+{LEARN_GAP}pt "
                 f"(s1 {'过' if ok1 else 'FAIL'}, s2 {'过' if ok2 else 'FAIL'})"
                 f" 且行为门偏离<随机参照({'过' if dev_ok else 'FAIL'}) 且 "
                 f"对照臂保持±{CTRL_TOL}pt({'过' if ctrl_ok else 'FAIL'})")
    if ok:
        verdict = ('达标（最小证伪通过）：a_first 标签+配对 return 差 '
                   'advantage 下学习闭环保有增益——学习闭环成立，继续')
    else:
        verdict = ('未达 → 按载体边界归档：完整规则集出牌接口 AWR 未检出'
                   '高于噪声的学习增益（三次同类失败：return 不敏感/标签'
                   '污染/降级动作+只正 A→本次改 a_first+配对差仍无增益）；'
                   '非项目失败、非 AI 退化；不再调参、不再换借口重跑')
    lines.append(f"[判定] {verdict}")
    for l in lines:
        print(l, flush=True)
    with open('data_rl/p79_falsif.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    logtxt = "\n".join(lines)
    must = ["[件0]", "取高者", "对照臂", "学习臂", "行为门偏离", "[判定]"]
    missing = [m for m in must if m not in logtxt]
    if missing:
        raise RuntimeError(f"日志字段缺失: {missing}")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()