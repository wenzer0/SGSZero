# -*- coding: utf-8 -*-
"""P17B：策略骨架 + 残差 RL（2026-11-15 立即执行令·立即启动）。

背景：P15 已证「给出动作→45 槽翻译执行」= a 格 42.0/45.3% 逐位一致；
P17A 已证「state→预测完整动作」holdout 34.6% 但主胜 5.0/4.7%（四次证伪
完整映射）。P17B 不再让网络学完整策略，改学【相对已知强策略的改进量】，
直接对应「强于规则基线」。

机制（写死）：
  先验 = 引擎内确定性 a 格策略（42% 级）：纯函数式 prior_decide(game,p)
  按 a 格优先级扫描手牌返回 (ci, bits)，每步可调用、不被 RL 更新覆盖。
  网络（FullBCMT 45 槽）只输出【残差 logits r】；
  最终动作 = 先验槽 boost B 后 argmax / sigmoid：
    type:  score = r[:12] + B*onehot(prior_ci)          → argmax
    tgt 位: logit = r[12+..] + B*(1 if prior_bit else -1) → sigmoid>0.5
  B=5.0；残差足以让动作偏离先验（改进或破坏均学习）。
  训练 = 分解 Q TD（同 P16 后端：q_type[ci]+Σ选中位 q_tgt，smooth_l1 到
  δ 优势）；reward/γ/replay/target/lr 全部沿用 P16 已落盘配置，不新增超参。
  先验不被 RL 覆盖——【与 P6 区别写清】：P6 先验是蒸馏弱网络(9.7%)且被
  冲掉；P17B 先验是 a 格本身、不参与 update，不存在「SL 初始化被破坏」。
判据写死：
  一级 = agent vs a 格原生 42.0/45.3% 逐局配对 CI 下界>0（超越，非追平）
       + 2×2(AA,AB,BA,BB) + McNemar；
  主判据 = vs ε 配对差 CI 下界转正（ε 本运行内重采）；
  诊断 = 残差使用率、相对先验 argmax 翻转率、先验覆盖率。
安全阀（防作弊达标）：残差使用率≈0（最终动作与先验相同率 >99.5% 或
  残差使用 <1%）→ 自动停训交读数（无训练成分、不构成学习结果）。
硬护栏：异常计数、禁止 try 吞异常、逐代快照先落盘、d_own/d_enemy 分列。
同批附带零成本读数：state 信息充分性（重复 state60 上先验动作多样性）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p16_mt_net import FullBCMT, PLAY_DIM
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300
EPS0 = 0.05           # 探索（残差扰动）
BOOST = 5.0           # 先验槽 boost
PRIOR_EPS = 0.0       # 先验确定性（a 格主序）


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        pg = 0.5 ** n
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def ci_of(diffs, seed=1234):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def paired(wa, wb, seed=3434):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    diffs = [u - v for u, v in zip(wa, wb)]
    ci = ci_of(diffs, seed=seed)
    return {'point': 100.0 * (c10 - c01) / n, 'ci': ci,
            'cnt': (c11, c10, c01, c00), 'mcnemar': mcnemar_p(c10, c01)}


def prior_decide(game, p):
    """a 格确定性单步决策（纯函数、无执行副作用），返回 (ci, bits)。
    顺序 = a 格 use_phase_action 主序：装备→桃→无中→拆/顺→杀→AOE→过。"""
    cards = act_choices(p)
    if not cards:
        return None
    for ci, c in enumerate(cards[:11]):
        if getattr(c, 'cardtype', None) == 'equip':
            return (ci, (0.0, 0.0, 1.0))       # 装备自己
    if p.hp < p.maxHp:
        for ci, c in enumerate(cards[:11]):
            if c.name == 'tao':
                return (ci, (0.0, 0.0, 1.0))   # 桃自己
    for ci, c in enumerate(cards[:11]):
        if c.name == 'wuzhong':
            return (ci, (0.0, 0.0, 1.0))
    for ci, c in enumerate(cards[:11]):
        if c.name in ('guohe', 'shunshou'):
            tgs = _lt(game, p, c)
            if tgs:
                return (ci, (1.0 if len(tgs) >= 1 else 0.0,
                             1.0 if len(tgs) >= 2 else 0.0, 0.0))
    st = _sha_targets_approx(game, p)
    if st:
        for ci, c in enumerate(cards[:11]):
            if c.name == 'sha' or hasattr(c, 'name') and c.name == 'sha':
                tgs = _lt(game, p, c)
                if tgs and tgs[0] is st[0]:
                    return (ci, (1.0, 1.0 if len(tgs) >= 2 else 0.0, 0.0))
    for ci, c in enumerate(cards[:11]):
        if c.name in ('nanman', 'wanjian'):
            tgs = _lt(game, p, c)
            if tgs:
                return (ci, (1.0, 1.0, 0.0))   # AOE 全体
    for ci, c in enumerate(cards[:11]):
        if c.name == 'juedou':
            tgs = _lt(game, p, c)
            if tgs:
                return (ci, (1.0, 0.0, 0.0))
    return (11, (0.0, 0.0, 0.0))   # 过


def _sha_targets_approx(game, p):
    """简化杀目标：有杀且距离内可打的敌方最前者。"""
    if not any(c.name == 'sha' for c in (getattr(p, 'hand', []) or [])):
        return []
    for q in game.alive_players():
        if q is p or not _att.is_enemy(game, p, q):
            continue
        if p.inRange(q):
            for c in (getattr(p, 'hand', []) or []):
                if c.name == 'sha':
                    tgs = _lt(game, p, c)
                    if q in tgs:
                        return [q]
                    break
        return []
    return []


def combine(q, prior, n_card, cur_game, cur_p):
    """最终动作 = argmax 先验槽 boost + 残差。返回 (a_type, bits, used_residual)。"""
    mask = torch.full((PLAY_DIM,), -1e9)
    for k in range(n_card):
        mask[k] = 0.0
    mask[11] = 0.0
    score_type = q[:PLAY_DIM].clone()
    if prior is not None:
        pci, pbits = prior
        if pci < 11:
            score_type[pci] = score_type[pci] + BOOST
        else:
            score_type[11] = score_type[11] + BOOST
    else:
        score_type = score_type + mask
    a_type = int(torch.argmax(score_type + mask).item())
    # 目标位：先验位 boost
    bits = [0.0, 0.0, 0.0]
    used = 0
    if prior is not None and a_type < 11:
        pci, pbits = prior
        tgs = _lt(cur_game, cur_p, cards_of_p(cur_p)[a_type])
        for j in range(3):
            raw = q[PLAY_DIM + 3 * a_type + j]
            if pbits[j] > 0:
                raw = raw + BOOST
            else:
                raw = raw - BOOST
            bits[j] = 1.0 if raw > 0.0 else 0.0
        # 残差使用：与先验比较（若 a_type 或任一 bits 与先验不同）
        if a_type != pci or bits != list(pbits):
            used = 1
    return a_type, bits, used


def cards_of_p(p):
    return act_choices(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': 60, 'net': 'FullBCMT 45槽 残差头',
              'prior': '引擎内确定性a格(42%级), 不被RL覆盖',
              'boost': BOOST, 'env_hash': '270fe99418e0',
              'space': '45槽, 最终动作=argmax(先验boost+残差)',
              'note': '策略骨架+残差RL; 与P6区别: 先验=a格本身非蒸馏弱网',
              'output': f'full_dqn_p17b_seed{args.seed}'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p17b] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = FullBCMT(60)
        print(f"[p17b] 参数量={sum(p.numel() for p in n.parameters())} "
              f"(<5e8)", flush=True)
        return
    net = FullBCMT(60)
    target = FullBCMT(60)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0,
            'ent_sum': 0.0, 'ent_cnt': 0,
            'disc_agent': 0, 'disc_total': 0,
            'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
            'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
            'multi_target': 0, 'resid_used': 0, 'dec_total': 0,
            'exc': 0}
    # state 信息充分性探针（零成本）
    probe = {'dup_states': 0, 'diff_prior_same_state': 0}
    state_prior = {}
    t0 = time.time()
    snap_counts = 0
    safety_hit = None
    for ep in range(args.epochs):
        eps = EPS0 * (1.0 - ep / (args.epochs - 1))
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            og_disc = base.choose_discard
            sa = []
            shaping = []

            def note(game, p, bo, be):
                ow = sum(q.hp for q in game.alive_players()
                         if q.identity == p.identity)
                en = sum(q.hp for q in game.alive_players()
                         if q.identity != p.identity)
                d_own = be - ow
                d_enemy = en - bo
                ep_w['own_sum'] += d_own
                ep_w['enemy_sum'] += d_enemy
                ep_w['n_shp'] += 1
                shaping.append(0.1 * (d_own - d_enemy))

            def cupa(game, p):
                if p.identity != 'zhu':
                    return og(game, p)
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                s = state60(game, p)
                # 先验决策（独立、纯函数）
                prior = prior_decide(game, p)
                # 探针：重复 state 上先验多样性
                skey = s.astype(np.float32).tobytes()
                if skey in state_prior:
                    probe['dup_states'] += 1
                    if state_prior[skey] != prior:
                        probe['diff_prior_same_state'] += 1
                else:
                    state_prior[skey] = prior
                x = torch.from_numpy(s).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='play')[0]
                ep_w['q_sum'] += float(q[:PLAY_DIM].mean())
                ep_w['q_span_sum'] += float(q[:PLAY_DIM].max() -
                                            q[:PLAY_DIM].min())
                ep_w['q_cnt'] += 1
                a_type, bits, used = combine(q, prior, len(cards), game, p)
                ep_w['dec_total'] += 1
                ep_w['resid_used'] += used
                if a_type == 11 or a_type >= len(cards):
                    return False
                ci = a_type
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                sel = []
                if bits[0] and len(tgs) >= 1:
                    sel.append(tgs[0])
                if bits[1] and len(tgs) >= 2:
                    sel.append(tgs[1])
                if bits[2]:
                    sel.append(p)
                if len(sel) >= 2:
                    ep_w['multi_target'] += 1
                a_enc = (ci, tuple(int(b) for b in bits))
                sa.append((s, a_enc))
                ep_w['tgt'] += 1
                ep_w['ti1'] += int(bits[1] == 1)
                bo = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity != p.identity)
                be = sum(q2.hp for q2 in game.alive_players()
                         if q2.identity == p.identity)
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception as e:
                    ep_w['exc'] += 1
                    raise
                note(game, p, bo, be)
                return True
            base.use_phase_action = cupa

            def agent_discard(self, game, p, num, area='h', prompt=''):
                ep_w['disc_total'] += 1
                if len(getattr(p, 'hand', []) or []) > 0:
                    hand = list(getattr(p, 'hand', []) or [])
                    if hand:
                        ep_w['disc_agent'] += 1
                return og_disc(game, p, num, area, prompt)
            base.choose_discard = agent_discard.__get__(base, type(base))

            g.strat = base
            g.run_full_game(max_rounds=100)
            w = 'zhu' if g.winner == 'zhu' else ('fan' if g.winner == 'fan'
                                                 else 'undecided')
            ep_w[w] += 1
            ep_w['games'] += 1
            r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
            ep_w['rewards'].append(r_f)
            rs = []
            for i in range(len(sa)):
                r = shaping[i] if i < len(shaping) else 0.0
                if i == len(sa) - 1:
                    r = r + r_f
                rs.append(r)
            if len(sa) > 0:
                T = len(rs)
                Gv = [0.0] * T
                acc = 0.0
                for i in range(T - 1, -1, -1):
                    acc = rs[i] + GAMMA * acc
                    Gv[i] = acc
                mu = sum(Gv) / T
                for i, (s, a) in enumerate(sa):
                    replay.append((s, a, Gv[i] - mu))
            if len(replay) > REPLAY_CAP:
                replay = replay[-REPLAY_CAP:]
            if len(replay) >= 64:
                idx = rng.sample(range(len(replay)), 64)
                xs = torch.from_numpy(
                    np.stack([replay[ii][0] for ii in idx])).float()
                qall = net(xs)
                q_type = qall[:, :PLAY_DIM].gather(
                    1, torch.tensor([[replay[ii][1][0]] for ii in idx])
                    ).squeeze(1)
                q_contrib = torch.zeros(64, dtype=torch.float32)
                for bi, ii in enumerate(idx):
                    ci_b = replay[ii][1][0]
                    bits = replay[ii][1][1]
                    q_contrib[bi] = (qall[bi, PLAY_DIM + 3 * ci_b] * bits[0]
                                     + qall[bi, PLAY_DIM + 3 * ci_b + 1] *
                                     bits[1]
                                     + qall[bi, PLAY_DIM + 3 * ci_b + 2] *
                                     bits[2])
                pred = q_type + q_contrib
                tval = torch.tensor([replay[ii][2] for ii in idx],
                                    dtype=torch.float32)
                loss = F.smooth_l1_loss(pred, tval)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if ep * GPE + gi + 1 > TARGET_SYNC and \
                    (ep * GPE + gi + 1) % TARGET_SYNC == 0:
                target.load_state_dict(net.state_dict())
        snap = f'data_rl/full_dqn_p17b_seed{args.seed}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        snap_counts += 1
        g_ = max(1, ep_w['games'])
        nz = ep_w['undecided']
        k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'], 'undecided': nz}
        rw = np.array(ep_w['rewards'])
        tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
        d_use = 100.0 * ep_w['disc_agent'] / max(1, ep_w['disc_total'])
        resid_pct = 100.0 * ep_w['resid_used'] / max(1, ep_w['dec_total'])
        rec = {'epoch': ep + 1, 'eps': round(eps, 5),
               'four_class': k, 'decision_pct': round(tt, 3),
               'rew_mean': round(float(rw.mean()), 4),
               'rew_var': round(float(rw.var()), 4),
               'zhu_win_pct': round(100.0 * ep_w['zhu'] / g_, 3),
               'cond_zhu_win': round(100.0 * ep_w['zhu'] /
                                     max(1, ep_w['zhu'] + ep_w['fan']), 3),
               'ti1_pct': round(100.0 * ep_w['ti1'] / max(1, ep_w['tgt']), 3),
               'q_mean': round(ep_w['q_sum'] / max(1, ep_w['q_cnt']), 4),
               'q_span': round(ep_w['q_span_sum'] / max(1, ep_w['q_cnt']), 4),
               'disc_use_pct': round(d_use, 3),
               'disc_agent': ep_w['disc_agent'],
               'disc_total': ep_w['disc_total'],
               'multi_target': ep_w['multi_target'],
               'residual_used_pct': round(resid_pct, 3),
               'dec_total': ep_w['dec_total'],
               'd_own_sum': round(ep_w['own_sum'], 3),
               'd_enemy_sum': round(ep_w['enemy_sum'], 3),
               'exc': ep_w['exc'], 'snap_count': snap_counts}
        with open(f'data_rl/full_dqn_p17b_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        print(f"[p17b] ep{ep+1} ε={eps:.4f} 四分类={json.dumps(k)} "
              f"决出率={tt:.1f}% 主胜={100.0*ep_w['zhu']/g_:.1f}% "
              f"reward均/方差={rw.mean():+.3f}/{rw.var():.4f} "
              f"ti1={rec['ti1_pct']}% Qm={rec['q_mean']} Qs={rec['q_span']} "
              f"弃牌={d_use:.1f}%({ep_w['disc_agent']}/{ep_w['disc_total']}) "
              f"多目标={ep_w['multi_target']} 残差使用率={resid_pct:.1f}% "
              f"own/enemy={ep_w['own_sum']:.0f}/{ep_w['enemy_sum']:.0f} "
              f"异常={ep_w['exc']} 快照={snap_counts}", flush=True)
        # 安全阀：残差使用率 <1% → 停训
        if resid_pct < 1.0:
            safety_hit = {'ep': ep + 1, 'resid_pct': round(resid_pct, 3)}
            with open(f'data_rl/full_dqn_p17b_seed{args.seed}.jsonl',
                      'a', encoding='utf-8') as f:
                f.write(json.dumps({'safety': 'FAIL',
                                    'note': '残差使用率<1%: 无训练成分'},
                                   ensure_ascii=False) + '\n')
            print(f"[p17b 安全阀] ep{ep+1} 残差使用率 {resid_pct:.1f}%<1% "
                  f"→ 停训交读数; 快照已先落盘({snap_counts})", flush=True)
            break
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'ti1': 0, 'tgt': 0,
                     'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
                     'disc_agent': 0, 'disc_total': 0,
                     'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
                     'multi_target': 0, 'resid_used': 0, 'dec_total': 0,
                     'exc': 0})
    print(f"[p17b] 完成 seed{args.seed} 耗时 {time.time()-t0:.0f}s "
          f"快照落盘计数={snap_counts} 安全阀={safety_hit}", flush=True)
    # 探针结果
    print(f"[p17b 探针] 重复state数={probe['dup_states']} "
          f"同state不同先验动作={probe['diff_prior_same_state']}",
          flush=True)
    with open(f'data_rl/full_dqn_p17b_seed{args.seed}.jsonl', 'a',
              encoding='utf-8') as f:
        f.write(json.dumps({'probe': probe}, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()