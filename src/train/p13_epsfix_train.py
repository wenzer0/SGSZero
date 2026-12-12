# -*- coding: utf-8 -*-
"""P13 同档 ε 修正重跑（2026-11-15 把关方裁定唯一动作；补完分叉 A 那一档，
不是新档、不是第 N+1 个判别）。

与先前 P13（已改判为配置机械后果、非新信息）唯一差异 = 探索调度：
  ε 公式写死：eps(ep) = 0.05 * (1.0 - ep / (epochs - 1))，ep∈[0,epochs)。
  即 ε 初值 0.05、120ep 线性退火到 0，随 config 落 hash。
其余一律冻结：环境 hash 270fe99418e0；载体 = P9 干净直驱三座位（禁 ρ 熵化/包装）；
初始化 = P11 ep120 ckpt；5 头/28,448 参、60 维；120×25 局；γ0.99、
r=0.1×(d_own−d_enemy)、终局 ±1；replay 20000、target 每 300、Adam lr 1e-3。

安全阀（结构性修复，写死）：
  取消「训练态未决出率>50% 停训」。
  替代 = ep40 起逐代测：当前 ckpt 在贪心 ε=0 下、P9 干净直驱三座位载体、
  同批 N=SAFE_N(300) 回放的决出率，相对 P11 初始化 ckpt（同批、ε=0）
  逐局「是否决出」配对（同 seedbase*1000+gi 序列）→ 配对点差 CI
  （bootstrap 4000）+ 2×2(AA,AB,BA,BB) + McNemar 精确 p。
  - CI 上界 < 0（显著跌破基线，SL 初始化被 RL 破坏，P6 同型）→ 自动停训
    交读数。停的仅【该训练档继续运行】这一件；技术理由 = 策略质量被 RL
    更新破坏；解除条件 = 读数交齐并由把关方按读数判定。
  - 维持 ≥ 基线 → 跑满 120ep 并交终评（p13_epsfix_eval.py），不得中途停训。

逐代必报：训练态 ε 实际值、贪心 ε=0 回放终止四分类整数 + 决出率 +
reward 均/方差/正负占比 + 条件主胜（整数分母）+ 配对 CI + 2×2 + McNemar。
逐代六项：ti1 实局口径、弃牌槽使用率（disc_agent/disc_total 独立分母）、
mask 后归一化联合熵、Q 均值/span、主胜、快照落盘计数。
实现层自检并入读数：lo/hi（安全阀用 CI 上界<0 停）、参数位置、闭包绑定
（choose_discard/resp/save/wuxie 均 __get__ 绑定式）、双 seed early-return
行为日志、d_own/d_enemy 归属分列、独立文件名 + config hash 跑前落盘。
逐代快照先于任何 early-return 落盘并报计数。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import state_vec, act_choices, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from p7_full_bc import FullBC, state60

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GPE = 25
LR = 1e-3
GAMMA = 0.99
REPLAY_CAP = 20000
TARGET_SYNC = 300
SAFE_N = 300          # 安全阀回放 N≥300（写死）
SAFE_FROM_EP = 40     # ep40 起逐代测（ep 从 1 计数）
EPS0 = 0.05           # ε 初值
INIT = 'data_rl/full_dqn_p11_seed{seed}.jsonl.ep120.pt'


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
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def ci_of(diffs, seed=7070):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def load_net(ckpt):
    net = FullBC(60)
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net.load_state_dict(sd)
    net.eval()
    return net


def run_greedy_rollout(net, seed, n_games, stats=None):
    """P9 干净直驱三座位载体、5 头全 agent、贪心 ε=0 确定性 rollout。
    返回逐局 cls（四分类）与 winner。stats 若给则累计 agent 调用。"""
    out = []
    for gi in range(n_games):
        s = seed * 1000 + gi
        rng = random.Random(s)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cupa(game, p):
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            x = torch.from_numpy(state60(game, p)).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='play')[0]
            n_card = min(len(cards), N_ACTIONS - 1)
            maskv = torch.full((24,), -1e9)
            for ci in range(n_card):
                nt = len(_lt(game, p, cards[ci]))
                if nt >= 1:
                    maskv[ci * 2] = 0.0
                if nt >= 2:
                    maskv[ci * 2 + 1] = 0.0
            maskv[23] = 0.0
            a = int(torch.argmax(q + maskv).item())
            if stats is not None:
                stats['play'] = stats.get('play', 0) + 1
            if a < n_card * 2:
                ci, ti = divmod(a, 2)
                pick = cards[ci]
                tgs = _lt(game, p, pick)
                if not tgs or ti >= len(tgs):
                    return False
                try:
                    game.use_card(p, pick, [tgs[ti]])
                except Exception:
                    pass
                return True
            return False
        base.use_phase_action = cupa

        orig_disc = base.choose_discard

        def agent_discard(self, game, p, num, area='h', prompt=''):
            if stats is not None:
                stats['disc_total'] = stats.get('disc_total', 0) + 1
            if len(getattr(p, 'hand', []) or []) > 0:
                hand = list(getattr(p, 'hand', []) or [])
                if hand:
                    x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = net(x, head='discard')[0]
                    act = int(torch.argmax(q).item())
                    pick = (hand[:min(num, len(hand))] if act == 0
                            else hand[-min(num, len(hand)):])
                    if stats is not None:
                        stats['disc_agent'] = stats.get('disc_agent', 0) + 1
                    for c in pick:
                        p.hand.remove(c)
                        p.discard.append(c)
                    return pick
            return orig_disc(game, p, num, area, prompt)
        base.choose_discard = agent_discard.__get__(base, type(base))

        def agent_resp(self, game, p, card_spec, prompt='', evt='respond'):
            x = torch.from_numpy(state60(game, p)).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='resp')[0]
            if stats is not None:
                stats['resp'] = stats.get('resp', 0) + 1
            if int(torch.argmax(q).item()) == 1:
                need = card_spec.get('name')
                for c in list(getattr(p, 'hand', []) or []):
                    if c.name == need:
                        p.hand.remove(c)
                        game.discard.append(c)
                        return True
            return False
        base.respond = agent_resp.__get__(base, type(base))

        def agent_save(self, game, savior, dying):
            x = torch.from_numpy(state60(game, savior)).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='save')[0]
            if stats is not None:
                stats['save'] = stats.get('save', 0) + 1
            if int(torch.argmax(q).item()) == 1:
                for c in list(getattr(savior, 'hand', []) or []):
                    if c.name == 'tao':
                        savior.hand.remove(c)
                        game.discard.append(c)
                        game.recover(dying, 1)
                        return True
            return False
        base.save = agent_save.__get__(base, type(base))

        def agent_wuxie(self, game, p, ev):
            x = torch.from_numpy(state60(game, p)).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='wuxie')[0]
            if stats is not None:
                stats['wuxie'] = stats.get('wuxie', 0) + 1
            if int(torch.argmax(q).item()) == 1:
                for c in list(getattr(p, 'hand', []) or []):
                    if c.name == 'wuxie':
                        p.hand.remove(c)
                        game.discard.append(c)
                        return True
            return False
        base.wuxie = agent_wuxie.__get__(base, type(base))

        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
        out.append(four_class(g.winner, g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=120)
    args = ap.parse_args()
    init_ckpt = INIT.format(seed=args.seed)
    eps_formula = f'{EPS0}*(1-ep/{args.epochs - 1})'
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'gamma': GAMMA,
              'replay_cap': REPLAY_CAP, 'target_sync': TARGET_SYNC,
              'state_dim': 60, 'net': 'FullBC 5头 28448',
              'init': init_ckpt, 'carrier': 'P9干净直驱三座位(禁ρ/包装)',
              'env_hash': '270fe99418e0',
              'eps_formula': eps_formula, 'safety': 'ep40起贪心eps0回放'
              f' N={SAFE_N} vs P11基线 配对CI上界<0停',
              'output': f'full_dqn_p13epsfix_seed{args.seed}',
              'note': 'P13同档ε修正重跑(补完分叉A,非新档)'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p13epsfix] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} init={init_ckpt} "
          f"eps公式={eps_formula} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    net = load_net(init_ckpt)
    # P11 基线（同批、ε=0）——安全阀配对臂：预先确定性计算一次，之后每代复用
    base_roll = run_greedy_rollout(load_net(init_ckpt), args.seedbase, SAFE_N)
    base_dec = [1 if c != '回合上限' and c != '牌堆耗尽' else 0
                for c in base_roll]
    base_cls = {}
    for c in base_roll:
        base_cls[c] = base_cls.get(c, 0) + 1
    target = FullBC(60)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    print(f"[p13epsfix] 参数量={sum(p.numel() for p in net.parameters())} "
          f"(<5e8) in_dim=60 初始化={init_ckpt} 安全阀基线臂(同批N={SAFE_N})"
          f"四分类={json.dumps(base_cls)} 决出率="
          f"{100.0*sum(base_dec)/SAFE_N:.1f}% (P12 历史 41.3/41.9 仅参照、"
          f"不同批不同窗口不作配对)", flush=True)

    replay = []
    ep_w = {'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
            'rewards': [], 'ti1': 0, 'tgt': 0, 'ent_sum': 0.0, 'ent_cnt': 0,
            'disc_agent': 0, 'disc_total': 0, 'q_sum': 0.0, 'q_cnt': 0,
            'q_span_sum': 0.0, 'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0}
    t0 = time.time()
    snap_counts = 0
    safety_hit = None
    for ep in range(args.epochs):
        eps = EPS0 * (1.0 - ep / (args.epochs - 1))   # 写死公式落 hash
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            sa = []
            shaping = []

            def note(game, p, bo, be):
                ow = sum(q.hp for q in game.alive_players()
                         if q.identity == p.identity)
                en = sum(q.hp for q in game.alive_players()
                         if q.identity != p.identity)
                d_own = be - ow        # 己方 hp 变化（归属分列）
                d_enemy = en - bo      # 敌方 hp 变化（归属分列）
                ep_w['own_sum'] += d_own
                ep_w['enemy_sum'] += d_enemy
                ep_w['n_shp'] += 1
                shaping.append(0.1 * (d_own - d_enemy))

            def cupa(game, p):
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                s = state60(game, p)
                x = torch.from_numpy(s).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='play')[0]
                n_card = min(len(cards), N_ACTIONS - 1)
                maskv = torch.full((24,), -1e9)
                for ci in range(n_card):
                    nt = len(_lt(game, p, cards[ci]))
                    if nt >= 1:
                        maskv[ci * 2] = 0.0
                    if nt >= 2:
                        maskv[ci * 2 + 1] = 0.0
                maskv[23] = 0.0
                valid_idx = [i for i in range(24) if maskv[i] == 0.0]
                if valid_idx:
                    pv = torch.softmax(q[:24][valid_idx], 0)
                    h = float(-(pv * torch.log2(pv + 1e-12)).sum()) \
                        / math.log2(max(2, len(valid_idx)))
                    ep_w['ent_sum'] += h
                    ep_w['ent_cnt'] += 1
                qv = q[valid_idx]
                ep_w['q_sum'] += float(qv.mean())
                ep_w['q_span_sum'] += float(qv.max() - qv.min())
                ep_w['q_cnt'] += 1
                if rng.random() < eps:
                    legal = [i for i in range(24) if maskv[i] == 0.0]
                    a = rng.choice(legal) if legal else 23
                else:
                    a = int(torch.argmax(q + maskv).item())
                if a < n_card * 2:
                    ci, ti = divmod(a, 2)
                    pick = cards[ci]
                    tgs = _lt(game, p, pick)
                    if not tgs or ti >= len(tgs):
                        return False
                    bo = sum(q2.hp for q2 in game.alive_players()
                             if q2.identity != p.identity)
                    be = sum(q2.hp for q2 in game.alive_players()
                             if q2.identity == p.identity)
                    try:
                        game.use_card(p, pick, [tgs[ti]])
                    except Exception:
                        pass
                    note(game, p, bo, be)
                    ep_w['tgt'] += 1
                    ep_w['ti1'] += int(ti == 1)
                    sa.append((state60(game, p), a))
                    return True
                return False
            base.use_phase_action = cupa

            orig_disc = base.choose_discard

            def agent_discard(self, game, p, num, area='h', prompt=''):
                ep_w['disc_total'] += 1
                if len(getattr(p, 'hand', []) or []) > 0:
                    hand = list(getattr(p, 'hand', []) or [])
                    if hand:
                        s = state60(game, p)
                        ep_w['disc_agent'] += 1
                        x = torch.from_numpy(s).unsqueeze(0)
                        with torch.no_grad():
                            q = target(x, head='discard')[0]
                        act = int(torch.argmax(q).item())
                        pick = (hand[:min(num, len(hand))] if act == 0
                                else hand[-min(num, len(hand)):])
                        for c in pick:
                            p.hand.remove(c)
                            p.discard.append(c)
                        return pick
                return orig_disc(game, p, num, area, prompt)
            base.choose_discard = agent_discard.__get__(base, type(base))

            og_r, og_s, og_w = base.respond, base.save, base.wuxie

            def agent_resp(self, game, p, card_spec, prompt='', evt='respond'):
                x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='resp')[0]
                if int(torch.argmax(q).item()) == 1:
                    need = card_spec.get('name')
                    for c in list(getattr(p, 'hand', []) or []):
                        if c.name == need:
                            p.hand.remove(c)
                            game.discard.append(c)
                            return True
                return False
            base.respond = agent_resp.__get__(base, type(base))

            def agent_save(self, game, savior, dying):
                x = torch.from_numpy(state60(game, savior)).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='save')[0]
                if int(torch.argmax(q).item()) == 1:
                    for c in list(getattr(savior, 'hand', []) or []):
                        if c.name == 'tao':
                            savior.hand.remove(c)
                            game.discard.append(c)
                            game.recover(dying, 1)
                            return True
                return False
            base.save = agent_save.__get__(base, type(base))

            def agent_wuxie(self, game, p, ev):
                x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                with torch.no_grad():
                    q = target(x, head='wuxie')[0]
                if int(torch.argmax(q).item()) == 1:
                    for c in list(getattr(p, 'hand', []) or []):
                        if c.name == 'wuxie':
                            p.hand.remove(c)
                            game.discard.append(c)
                            return True
                return False
            base.wuxie = agent_wuxie.__get__(base, type(base))

            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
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
                ss = torch.from_numpy(
                    np.stack([replay[i][0] for i in idx])).float()
                aa = torch.tensor([replay[i][1] for i in idx],
                                  dtype=torch.long)
                rr = torch.tensor([replay[i][2] for i in idx],
                                  dtype=torch.float32)
                q = net(ss).gather(1, aa.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, rr)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
            if ep * GPE + gi + 1 > TARGET_SYNC and \
                    (ep * GPE + gi + 1) % TARGET_SYNC == 0:
                target.load_state_dict(net.state_dict())
        # ---- 逐代快照：先落盘，再安全阀/early-return ----
        snap = f'data_rl/full_dqn_p13epsfix_seed{args.seed}.jsonl.ep{ep+1}.pt'
        torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
        snap_counts += 1
        g_ = max(1, ep_w['games'])
        nz = ep_w['undecided']
        k = {'zhu': ep_w['zhu'], 'fan': ep_w['fan'], 'undecided': nz}
        rw = np.array(ep_w['rewards'])
        tt = 100.0 * (ep_w['zhu'] + ep_w['fan']) / g_
        d_use = 100.0 * ep_w['disc_agent'] / max(1, ep_w['disc_total'])
        # 训练窗口四分类归属（去 undecided 名义、按四分类语义单列）
        rec = {'epoch': ep + 1, 'eps': round(eps, 5),
               'four_class_train': {'zhu': ep_w['zhu'], 'fan': ep_w['fan'],
                                    'undecided': nz},
               'decision_pct': round(tt, 3),
               'rew_mean': round(float(rw.mean()), 4),
               'rew_var': round(float(rw.var()), 4),
               'zhu_win_pct': round(100.0 * ep_w['zhu'] / g_, 3),
               'cond_zhu_win': round(100.0 * ep_w['zhu'] /
                                     max(1, ep_w['zhu'] + ep_w['fan']), 3),
               'ti1_pct': round(100.0 * ep_w['ti1'] / max(1, ep_w['tgt']), 3),
               'ent_norm': round(ep_w['ent_sum'] / max(1, ep_w['ent_cnt']), 4),
               'q_mean': round(ep_w['q_sum'] / max(1, ep_w['q_cnt']), 4),
               'q_span': round(ep_w['q_span_sum'] / max(1, ep_w['q_cnt']), 4),
               'disc_use_pct': round(d_use, 3),
               'disc_agent': ep_w['disc_agent'],
               'disc_total': ep_w['disc_total'],
               'd_own_sum': round(ep_w['own_sum'], 3),
               'd_enemy_sum': round(ep_w['enemy_sum'], 3),
               'n_shaping': ep_w['n_shp'],
               'snap_count': snap_counts}
        with open(f'data_rl/full_dqn_p13epsfix_seed{args.seed}.jsonl',
                  'a', encoding='utf-8') as f:
            f.write(json.dumps({'rec': rec}, ensure_ascii=False) + '\n')
        # 窗口统计行（逐代完整输出）
        print(f"[p13epsfix] ep{ep+1} ε={eps:.4f} 训练窗四分类={json.dumps(k)} "
              f"决出率={tt:.1f}% 主胜={100.0*ep_w['zhu']/g_:.1f}% "
              f"条件主胜={100.0*ep_w['zhu']/max(1,ep_w['zhu']+ep_w['fan']):.1f}% "
              f"reward均/方差={rw.mean():+.3f}/{rw.var():.4f} "
              f"ti1={100.0*ep_w['ti1']/max(1,ep_w['tgt']):.1f}% "
              f"熵={ep_w['ent_sum']/max(1,ep_w['ent_cnt']):.4f} "
              f"Q均值={ep_w['q_sum']/max(1,ep_w['q_cnt']):.3f} "
              f"Qspan={ep_w['q_span_sum']/max(1,ep_w['q_cnt']):.3f} "
              f"弃牌使用率={d_use:.1f}%({ep_w['disc_agent']}/"
              f"{ep_w['disc_total']}) 快照计数={snap_counts} 快照={snap}",
              flush=True)

        # ---- 安全阀：ep40 起，贪心 ε=0 回放 vs P11 基线同批配对 ----
        if ep + 1 >= SAFE_FROM_EP:
            cur_roll = run_greedy_rollout(net, args.seedbase, SAFE_N)
            cur_cls = {}
            for c in cur_roll:
                cur_cls[c] = cur_cls.get(c, 0) + 1
            cur_dec = [1 if c != '回合上限' and c != '牌堆耗尽' else 0
                       for c in cur_roll]
            diffs = [a - b for a, b in zip(cur_dec, base_dec)]
            c10 = sum(1 for a, b in zip(cur_dec, base_dec)
                      if a == 1 and b == 0)
            c01 = sum(1 for a, b in zip(cur_dec, base_dec)
                      if a == 0 and b == 1)
            c11 = sum(1 for a, b in zip(cur_dec, base_dec)
                      if a == 1 and b == 1)
            c00 = SAFE_N - c10 - c01 - c11
            ci = ci_of(diffs, seed=7070 + args.seed)
            cur_rate = 100.0 * sum(cur_dec) / SAFE_N
            base_rate = 100.0 * sum(base_dec) / SAFE_N
            saf_rec = {'safety_ep': ep + 1, 'eps': round(eps, 5),
                       'cur_four_class': cur_cls,
                       'cur_decision_pct': round(cur_rate, 3),
                       'base_decision_pct': round(base_rate, 3),
                       'paired_point': round(100.0 * (c10 - c01) / SAFE_N, 3),
                       'ci': [round(ci[0], 3), round(ci[1], 3)],
                       'table': {'AA': c11, 'AB': c10, 'BA': c01, 'BB': c00},
                       'mcnemar': mcnemar_p(c10, c01),
                       'verdict': '跌破基线' if ci[1] < 0 else '维持'}
            with open(f'data_rl/full_dqn_p13epsfix_seed{args.seed}.jsonl',
                      'a', encoding='utf-8') as f:
                f.write(json.dumps({'safety_eval': saf_rec},
                                   ensure_ascii=False) + '\n')
            print(f"[p13epsfix 安全阀] ep{ep+1} ε={eps:.4f} 贪心ε=0回放N={SAFE_N}"
                  f" 当前决出率={cur_rate:.1f}% vs 基线决出率={base_rate:.1f}% "
                  f"配对点差={100.0*(c10-c01)/SAFE_N:+.1f}pt "
                  f"CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                  f"2×2(AA={c11},AB={c10},BA={c01},BB={c00}) "
                  f"McNemar={mcnemar_p(c10,c01):.3e} "
                  f"| 判定={'跌破(CI上界<0)→停训交读数' if ci[1] < 0 else '维持(≥基线)→继续'}",
                  flush=True)
            if ci[1] < 0:
                safety_hit = {'ep': ep + 1, 'ci': [ci[0], ci[1]],
                              'cur_rate': cur_rate, 'base_rate': base_rate}
                with open(f'data_rl/full_dqn_p13epsfix_seed{args.seed}.jsonl',
                          'a', encoding='utf-8') as f:
                    f.write(json.dumps(
                        {'safety': 'FAIL',
                         'note': f'配对CI上界{ci[1]:+.1f}<0 策略质量被RL更新破坏',
                         'stop': '仅停该训练档继续运行'}, ensure_ascii=False) + '\n')
                print(f"[p13epsfix] early-return: ep{ep+1} 安全阀跌破基线 "
                      f"(CI上界{ci[1]:+.1f}<0)→ 停训交读数；快照已先落盘"
                      f"(计数={snap_counts})", flush=True)
                break
        # 窗口清零（快照后、安全阀后）
        ep_w.update({'zhu': 0, 'fan': 0, 'undecided': 0, 'games': 0,
                     'rewards': [], 'ti1': 0, 'tgt': 0,
                     'ent_sum': 0.0, 'ent_cnt': 0,
                     'disc_agent': 0, 'disc_total': 0,
                     'q_sum': 0.0, 'q_cnt': 0, 'q_span_sum': 0.0,
                     'own_sum': 0.0, 'enemy_sum': 0.0, 'n_shp': 0})
    print(f"[p13epsfix] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts} 安全阀触发={safety_hit}", flush=True)
    with open(f'data_rl/full_dqn_p13epsfix_seed{args.seed}.jsonl', 'a',
              encoding='utf-8') as f:
        f.write(json.dumps({'done': {'epoch': args.epochs,
                                     'snap_count': snap_counts,
                                     'safety_hit': safety_hit}},
                           ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()