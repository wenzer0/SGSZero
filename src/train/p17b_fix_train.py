# -*- coding: utf-8 -*-
"""P17B 同档修正重跑（2026-11-15 执行令·唯一变量 = 先验 boost 退火/可学习化）。

把关方四条判据缺陷认领：① 未写死先验须与 a 格原生等价性校验（实现成
简化重写策略、本身强 15pt）；② boost=5.0 写死且远大于残差量级 → 残差被
结构锁死、安全阀必然触发；③ 一级判据写「超越 a 格」而先验单靠自己就超越；
④ 未写先验消融归因判据。本档修正：
  唯一变量 = boost 退火：boost(ep) = 5.0 * (1 - ep/(epochs-1)) 线性到 0，
  跑前写死落 hash；让残差有实际参与决策的可能。
其余全部沿用 P17B 已落盘配置：45 槽、60 维、双 seed 20261127/20281127、
120×25 局、reward/γ/replay/target/lr 沿用 P16、参数量 31,157 实际整数
<5e8、逐代快照先于任何 early-return 落盘并报计数。不新增超参、
不改动作空间、不改 reward、不扩容量/轮次。输出独立文件名 +
config hash 跑前落盘。
新增硬前置（同批读数交齐、不单独设闸门）：
  (a) 先验消融臂（关先验、只留残差网络单独评）→ 终评脚本
  (b) 先验等价性校验（prior_decide 单独回放 vs a 格原生配对）→ 终评脚本
  (c) 逐代残差使用率 / argmax 翻转率 / 先验覆盖率 / boost 实际值，整数分母。
安全阀改写：残差使用率 <1% 【且】boost 已退火到 ≤0.5 仍不参与决策 → 才判
无训练成分、自动停训交读数。异常计数、禁止 try 吞异常。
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
EPS0 = 0.05
BOOST0 = 5.0
BOOST1 = 0.0          # 终值


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


def _sha_targets_approx(game, p):
    """简化杀目标：有杀且距离内可打的敌方最前者（与 P17B 版同一实体）。"""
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


def prior_decide(game, p):
    """a 格优先级确定性单步决策（纯函数、无执行副作用）；与 P17B 版同一实体。"""
    cards = act_choices(p)
    if not cards:
        return None
    for ci, c in enumerate(cards[:11]):
        if getattr(c, 'cardtype', None) == 'equip':
            return (ci, (0.0, 0.0, 1.0))
    if p.hp < p.maxHp:
        for ci, c in enumerate(cards[:11]):
            if c.name == 'tao':
                return (ci, (0.0, 0.0, 1.0))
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
            if c.name == 'sha':
                tgs = _lt(game, p, c)
                if tgs and len(tgs) >= 1:
                    return (ci, (1.0, 1.0 if len(tgs) >= 2 else 0.0, 0.0))
                break
    for ci, c in enumerate(cards[:11]):
        if c.name in ('nanman', 'wanjian'):
            tgs = _lt(game, p, c)
            if tgs:
                return (ci, (1.0, 1.0, 0.0))
    for ci, c in enumerate(cards[:11]):
        if c.name == 'juedou':
            tgs = _lt(game, p, c)
            if tgs:
                return (ci, (1.0, 0.0, 0.0))
    return (11, (0.0, 0.0, 0.0))


def _has_sha(game, p):
    return any(c.name == 'sha' for c in (getattr(p, 'hand', []) or []))


def combine(q, prior, n_card, cur_game, cur_p, boost):
    """最终动作 = argmax(先验槽 boost + 残差)。返回 (a_type, bits, used)。"""
    mask = torch.full((PLAY_DIM,), -1e9)
    for k in range(n_card):
        mask[k] = 0.0
    mask[11] = 0.0
    score_type = q[:PLAY_DIM].clone()
    if prior is not None:
        pci, _p = prior
        if pci < 11:
            score_type[pci] = score_type[pci] + boost
        else:
            score_type[11] = score_type[11] + boost
    else:
        score_type = score_type + mask
    a_type = int(torch.argmax(score_type + mask).item())
    bits = [0.0, 0.0, 0.0]
    used = 0
    if prior is not None and a_type < 11:
        pci, pbits = prior
        tgs = _lt(cur_game, cur_p, act_choices(cur_p)[a_type])
        for j in range(3):
            raw = q[PLAY_DIM + 3 * a_type + j]
            raw = raw + boost if pbits[j] > 0 else raw - boost
            bits[j] = 1.0 if raw > 0.0 else 0.0
        if a_type != pci or bits != list(pbits):
            used = 1
    return a_type, bits, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args()
    boost_formula = f'{BOOST0}*(1-ep/{args.epochs-1})'
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': 60, 'net': 'FullBCMT 45槽 残差头',
              'prior': '引擎内确定性a格简化策略(不被RL覆盖)',
              'boost_formula': boost_formula,
              'ablation': '终评含先验消融臂与先验等价性校验',
              'env_hash': '270fe99418e0',
              'output': f'full_dqn_p17bfix_seed{args.seed}',
              'note': 'P17B同档修正: 唯一变量=boost退火5.0→0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p17bfix] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = FullBCMT(60)
        print(f"[p17bfix] 参数量={sum(p.numel() for p in n.parameters())} "
              f"(<5e8)", flush=True)
        return
    net = FullBCMT(60)
    target = FullBCMT(60)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0,
            'disc_agent': 0, 'disc_total': 0,
            'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
            'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
            'multi_target': 0, 'resid_used': 0, 'dec_total': 0,
            'exc': 0}
    probe = {'dup_states': 0, 'diff_prior_same_state': 0}
    state_prior = {}
    t0 = time.time()
    snap_counts = 0
    safety_hit = None
    for ep in range(args.epochs):
        eps = EPS0 * (1.0 - ep / (args.epochs - 1))
        boost = BOOST0 * (1.0 - ep / (args.epochs - 1))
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
                prior = prior_decide(game, p)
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
                a_type, bits, used = combine(q, prior, len(cards), game, p,
                                             boost)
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
        snap = f'data_rl/full_dqn_p17bfix_seed{args.seed}.jsonl.ep{ep+1}.pt'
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
               'boost': round(boost, 4),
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
        with open(f'data_rl/full_dqn_p17bfix_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        print(f"[p17bfix] ep{ep+1} ε={eps:.4f} boost={boost:.3f} "
              f"四分类={json.dumps(k)} 决出率={tt:.1f}% "
              f"主胜={100.0*ep_w['zhu']/g_:.1f}% "
              f"reward均/方差={rw.mean():+.3f}/{rw.var():.4f} "
              f"ti1={rec['ti1_pct']}% Qm={rec['q_mean']} Qs={rec['q_span']} "
              f"弃牌={d_use:.1f}%({ep_w['disc_agent']}/{ep_w['disc_total']}) "
              f"多目标={ep_w['multi_target']} 残差使用率={resid_pct:.1f}% "
              f"异常={ep_w['exc']} 快照={snap_counts}", flush=True)
        # 安全阀：残差使用率<1% 且 boost≤0.5 → 无训练成分停训
        if resid_pct < 1.0 and boost <= 0.5:
            safety_hit = {'ep': ep + 1, 'resid_pct': round(resid_pct, 3),
                          'boost': round(boost, 4)}
            with open(f'data_rl/full_dqn_p17bfix_seed{args.seed}.jsonl',
                      'a', encoding='utf-8') as f:
                f.write(json.dumps({'safety': 'FAIL',
                                    'note': '残留率<1%且boost≤0.5: 无训练成分'},
                                   ensure_ascii=False) + '\n')
            print(f"[p17bfix 安全阀] ep{ep+1} 残差使用率 {resid_pct:.1f}%<1% "
                  f"且 boost {boost:.3f}≤0.5 → 停训交读数; 快照已先落盘"
                  f"({snap_counts})", flush=True)
            break
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'ti1': 0, 'tgt': 0,
                     'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
                     'disc_agent': 0, 'disc_total': 0,
                     'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0,
                     'multi_target': 0, 'resid_used': 0, 'dec_total': 0,
                     'exc': 0})
    print(f"[p17bfix] 完成 seed{args.seed} 耗时 {time.time()-t0:.0f}s "
          f"快照落盘计数={snap_counts} 安全阀={safety_hit}", flush=True)
    print(f"[p17bfix 探针] 重复state={probe['dup_states']} "
          f"同state不同先验动作={probe['diff_prior_same_state']}", flush=True)


if __name__ == '__main__':
    main()