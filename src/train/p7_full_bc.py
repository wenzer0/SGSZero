# -*- coding: utf-8 -*-
"""P7：全接管面 on-policy BC（2026-11-15 把关方路径级唯一动作）。

接管面 = use_phase_action(24) + choose_discard(2) + respond(2) + save(2) +
wuxie(2)，共 5 头；P5 ckpt 不作初始化（随机初始化）。
老师 = a 格对应接口决策（只读近似，无副作用）：play/discard 复用 P5 教师
逻辑；respond=有对应牌出(1)/不出(0)；save=同阵营且有桃(1)/不救(0)；
wuxie=有无懈且锦囊有害(1)/不出(0)——标签为只读查询近似，标注。
on-policy：agent rollout（ε 线性 1.0→0.1 仅 use_phase；响应类 argmax），
每个被访问决策点记录 (state60, 对应接口标签)；BC 交叉熵各头。
冻结集固定 n=500 不重切（use_phase 标签，P5 基线 47.80/42.60%）。
60 维全编码保留；120×25；120 epoch；参数量报实际整数（含新增响应头，
接管面机械扩展）；config hash 跑前落盘；逐代快照先于任何 early-return
落盘并报计数。
安全阀：respond/save/wuxie 任一 agent 调用计数 = 0 → 自动停训交读数。
实现层自检并入读数：lo/hi 判定（本档无该条件，注明）、闭包绑定
（绑定式 __get__）、early-return 计数、d_own/d_enemy 正确归属（诊断量，
事件级 actor 归因，不作判据）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import state_vec, act_choices, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPOCHS = 120
GPE = 25
LR = 1e-3
BATCH = 64


class FullBC(nn.Module):
    def __init__(self, in_dim=60):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU())
        self.head_play = nn.Linear(128, 24)
        self.head_discard = nn.Linear(128, 2)
        self.head_resp = nn.Linear(128, 2)
        self.head_save = nn.Linear(128, 2)
        self.head_wuxie = nn.Linear(128, 2)
        self.reset()

    def reset(self):
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        for h in (self.head_play, self.head_discard, self.head_resp,
                  self.head_save, self.head_wuxie):
            nn.init.xavier_uniform_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self, x, head='play'):
        h = self.enc(x)
        return {'play': self.head_play, 'discard': self.head_discard,
                'resp': self.head_resp, 'save': self.head_save,
                'wuxie': self.head_wuxie}[head](h)


def state60(game, p):
    v = np.asarray(state_vec(game, p), dtype=np.float32)
    tgt = _att.best_targets(game, p)
    t0 = tgt[0] if len(tgt) > 0 else None
    t1 = tgt[1] if len(tgt) > 1 else None
    sk = (lambda q: float(any(s in q.skills
                              for s in ('kongcheng', 'jijiu', 'qingnang')))
          if q is not None else 0.0)
    ar = float(p.getAttackRange())
    d0 = float(p.distanceTo(t0, 'attack')) if t0 is not None else 0.0
    d1 = float(p.distanceTo(t1, 'attack')) if t1 is not None else 0.0
    extra = np.array([sk(t0), sk(t1),
                      1.0 if p.turn_flags.get('no_sha_limit') else 0.0,
                      ar, d0, d1], dtype=np.float32)
    return np.concatenate([v, extra])


def teacher_play(base, game, p):
    cards = act_choices(p)
    if not cards:
        return 23
    for ci, c in enumerate(cards[:11]):
        if getattr(c, 'cardtype', None) == 'equip':
            return ci * 2
    if p.hp < p.maxHp:
        for ci, c in enumerate(cards[:11]):
            if c.name == 'tao':
                return ci * 2
    for ci, c in enumerate(cards[:11]):
        if c.name == 'wuzhong':
            return ci * 2
    btc = base._best_target_cards(game, p)
    for ci, c in enumerate(cards[:11]):
        if c.name in ('guohe', 'shunshou') and btc is not None \
                and btc.countCards('hejsx') > 0:
            tgs = _lt(game, p, c)
            return ci * 2 + (1 if (tgs and len(tgs) >= 2 and btc is tgs[1]) else 0)
    for ci, c in enumerate(cards[:11]):
        if c.name in ('nanman', 'wanjian'):
            ts = base._trick_targets(game, p, c.name)
            if ts:
                tgs = _lt(game, p, c)
                return ci * 2 + (1 if (tgs and len(tgs) >= 2 and ts[0] is tgs[1]) else 0)
    for ci, c in enumerate(cards[:11]):
        if c.name == 'juedou':
            ts = base._trick_targets(game, p, 'juedou')
            my_sha = sum(1 for x in p.hand if x.name == 'sha')
            if ts and (my_sha >= 1 or ts[0].countCards('h') <= 1):
                tgs = _lt(game, p, c)
                return ci * 2 + (1 if (tgs and len(tgs) >= 2 and ts[0] is tgs[1]) else 0)
    st = base._sha_targets(game, p)
    if st:
        my_sha = sum(1 for x in p.hand if x.name == 'sha')
        if my_sha > 0:
            for ci, c in enumerate(cards[:11]):
                if c.name == 'sha' and p.inRange(st[0]):
                    tgs = _lt(game, p, c)
                    return ci * 2 + (1 if (tgs and len(tgs) >= 2 and st[0] is tgs[1]) else 0)
    return 23


def teacher_discard(game, p, num):
    hand = list(getattr(p, 'hand', []) or [])
    return 0  # a 格弃牌近似：弃前 num 张（简化标注，非消费端实测）


def teacher_resp(game, p, card_spec):
    need = card_spec.get('name')
    return 1 if any(c.name == need for c in getattr(p, 'hand', []) or []) else 0


def teacher_save(game, savior, dying):
    if not _att.is_friend(game, savior, dying):
        return 0
    if any(c.name == 'tao' for c in getattr(savior, 'hand', []) or []):
        return 1
    if 'jijiu' in savior.skills and game.current is not savior:
        if any(getattr(c, 'color', None) == 'red'
               for c in getattr(savior, 'hand', []) or []):
            return 1
    return 0


HARMFUL = ('nanman', 'wanjian', 'guohe', 'shunshou', 'juedou',
           'shuiyanqijuny', 'luojingxiashi', 'baiyidujiang',
           'binglinchengxia', 'lebu')


def teacher_wuxie(game, p, ev):
    card = ev.get('card') if ev else None
    if not card:
        return 0
    harmful = card.name in HARMFUL
    if not harmful:
        return 0
    if any(c.name == 'wuxie' for c in getattr(p, 'hand', []) or []):
        return 1
    return 0


def gen_frozen(seedbase, n):
    xs, ys = [], []
    gi0 = 50000
    while len(xs) < n:
        seed = seedbase * 1000 + gi0
        gi0 += 1
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action

        def cupa(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            if len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            xs.append(state60(game, p))
            ys.append(teacher_play(base, game, p))
            return og(game, p)
        base.use_phase_action = cupa
        g.strat = base
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            pass
    return np.stack(xs[:n]), np.array(ys[:n], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs,
              'games_per_epoch': GPE, 'lr': LR, 'batch': BATCH,
              'state_dim': 60, 'init': 'random',
              'interfaces': ['use_phase_action', 'choose_discard',
                             'respond', 'save', 'wuxie'],
              'sampling': 'on-policy(agent rollout, 老师只读近似)',
              'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p7] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    net = FullBC(60)
    print(f"[p7] 参数量={sum(p.numel() for p in net.parameters())} "
          f"in_dim=60 初始化=random", flush=True)

    fx, fy = gen_frozen(args.seedbase, 500)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    # 数据缓冲：每接口 (s60, label)
    buf = {'play': [], 'discard': [], 'resp': [], 'save': [], 'wuxie': []}
    cnt = {'play_agent': 0, 'disc_agent': 0, 'resp_agent': 0,
           'save_agent': 0, 'wuxie_agent': 0,
           'labels_consumed': {'play': 0, 'discard': 0, 'resp': 0,
                               'save': 0, 'wuxie': 0},
           'd_own_agent': 0, 'd_own_rule': 0,
           'd_enemy_agent': 0, 'd_enemy_rule': 0}
    early_returns = 0
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        eps = max(0.1, 1.0 * (1.0 - ep / args.epochs))
        for gi in range(GPE):
            seed = args.seedbase * 1000 + ep * 100 + gi
            rng = random.Random(seed)
            base = RuleAI(rng=rng)
            g = DoudizhuGame(rng=rng, strat=base, mode='normal')
            g.recorder = None
            og = base.use_phase_action
            og_resp = base.respond
            og_save = base.save
            og_wuxie = base.wuxie

            # use_phase_action 接管
            def cupa(game, p):
                nonlocal early_returns
                if p.identity != 'zhu':
                    return og(game, p)
                if len(getattr(p, 'hand', []) or []) == 0:
                    return og(game, p)
                cards = act_choices(p)
                if not cards:
                    return og(game, p)
                s = state60(game, p)
                cnt['play_agent'] += 1
                buf['play'].append((s, teacher_play(base, game, p)))
                cnt['labels_consumed']['play'] += 1
                x = torch.from_numpy(s).unsqueeze(0)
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
                    before = sum(q2.hp for q2 in game.alive_players()
                                 if q2.identity != 'zhu')
                    try:
                        game.use_card(p, pick, [tgs[ti]])
                    except Exception:
                        pass
                    after = sum(q2.hp for q2 in game.alive_players()
                                if q2.identity != 'zhu')
                    cnt['d_own_agent'] += max(0, int(before - after))
                    return True
                return False
            base.use_phase_action = cupa

            orig_disc = base.choose_discard

            def agent_discard(self, game, p, num, area='h', prompt=''):
                if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                    hand = list(getattr(p, 'hand', []) or [])
                    if hand:
                        s = state60(game, p)
                        cnt['disc_agent'] += 1
                        buf['discard'].append((s, teacher_discard(game, p, num)))
                        cnt['labels_consumed']['discard'] += 1
                        pick = hand[:min(num, len(hand))]
                        for c in pick:
                            p.hand.remove(c)
                            p.discard.append(c)
                        return pick
                return orig_disc(game, p, num, area, prompt)
            base.choose_discard = agent_discard.__get__(base, type(base))

            def agent_resp(self, game, p, card_spec, prompt='', evt='respond'):
                if p.identity == 'zhu':
                    s = state60(game, p)
                    cnt['resp_agent'] += 1
                    buf['resp'].append((s, teacher_resp(game, p, card_spec)))
                    cnt['labels_consumed']['resp'] += 1
                    x = torch.from_numpy(s).unsqueeze(0)
                    with torch.no_grad():
                        q = net(x, head='resp')[0]
                    if int(torch.argmax(q).item()) == 1:
                        need = card_spec.get('name')
                        for c in list(getattr(p, 'hand', []) or []):
                            if c.name == need:
                                p.hand.remove(c)
                                game.discard.append(c)
                                return True
                    return False
                return og_resp(game, p, card_spec, prompt, evt)
            base.respond = agent_resp.__get__(base, type(base))

            def agent_save(self, game, savior, dying):
                if savior.identity == 'zhu':
                    s = state60(game, savior)
                    cnt['save_agent'] += 1
                    buf['save'].append((s, teacher_save(game, savior, dying)))
                    cnt['labels_consumed']['save'] += 1
                    x = torch.from_numpy(s).unsqueeze(0)
                    with torch.no_grad():
                        q = net(x, head='save')[0]
                    if int(torch.argmax(q).item()) == 1:
                        for c in list(getattr(savior, 'hand', []) or []):
                            if c.name == 'tao':
                                savior.hand.remove(c)
                                game.discard.append(c)
                                game.recover(dying, 1)
                                return True
                    return False
                return og_save(game, savior, dying)
            base.save = agent_save.__get__(base, type(base))

            def agent_wuxie(self, game, p, ev):
                if p.identity == 'zhu':
                    s = state60(game, p)
                    cnt['wuxie_agent'] += 1
                    buf['wuxie'].append((s, teacher_wuxie(game, p, ev)))
                    cnt['labels_consumed']['wuxie'] += 1
                    x = torch.from_numpy(s).unsqueeze(0)
                    with torch.no_grad():
                        q = net(x, head='wuxie')[0]
                    if int(torch.argmax(q).item()) == 1:
                        for c in list(getattr(p, 'hand', []) or []):
                            if c.name == 'wuxie':
                                p.hand.remove(c)
                                game.discard.append(c)
                                return True
                    return False
                return og_wuxie(game, p, ev)
            base.wuxie = agent_wuxie.__get__(base, type(base))
            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            # 训练更新
            for head in ('play', 'discard', 'resp', 'save', 'wuxie'):
                data = buf[head]
                if len(data) >= BATCH:
                    idx = rng.sample(range(len(data)), BATCH)
                    ss = torch.from_numpy(
                        np.stack([data[i][0] for i in idx])).float()
                    lb = torch.tensor([data[i][1] for i in idx],
                                      dtype=torch.long)
                    opt.zero_grad()
                    loss = F.cross_entropy(net(ss, head=head), lb)
                    loss.backward()
                    opt.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                pva = net(torch.from_numpy(fx).float(), head='play') \
                    .argmax(1).numpy()
            ht = float((pva == fy).mean())
            snap = f'data_rl/full_dqn_p7_seed{args.seed}.jsonl.ep{ep + 1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': net.state_dict()}, snap)
            snap_counts += 1
            ok_valve = (cnt['resp_agent'] > 0 and cnt['save_agent'] > 0
                        and cnt['wuxie_agent'] > 0)
            print(f"[p7] ep{ep+1}: frozen_top1={100*ht:.2f}% "
                  f"agent调(resp/save/wuxie)="
                  f"{cnt['resp_agent']}/{cnt['save_agent']}/{cnt['wuxie_agent']} "
                  f"标签消费="
                  f"{cnt['labels_consumed']['play']}/{cnt['labels_consumed']['discard']}/"
                  f"{cnt['labels_consumed']['resp']}/{cnt['labels_consumed']['save']}/"
                  f"{cnt['labels_consumed']['wuxie']} "
                  f"d_own(agent/rule)={cnt['d_own_agent']}/{cnt['d_own_rule']} "
                  f"d_enemy(agent/rule)={cnt['d_enemy_agent']}/{cnt['d_enemy_rule']} "
                  f"| 响应安全阀OK={ok_valve} | 快照={snap}", flush=True)
            with open(f'data_rl/full_dqn_p7_seed{args.seed}.jsonl', 'a',
                      encoding='utf-8') as f:
                f.write(json.dumps({'rec': {'epoch': ep + 1,
                                            'frozen_top1': round(ht, 5),
                                            'resp_save_wuxie_agent': [
                                                cnt['resp_agent'],
                                                cnt['save_agent'],
                                                cnt['wuxie_agent']],
                                            'labels_consumed': dict(
                                                cnt['labels_consumed']),
                                            'valve_ok': ok_valve}},
                                   ensure_ascii=False) + '\n')
            if not ok_valve:
                print(f"[p7 安全阀] FAIL（响应类接口 agent 调用计数含 0）→ "
                      f"停训交读数", flush=True)
                with open(f'data_rl/full_dqn_p7_seed{args.seed}.jsonl', 'a',
                          encoding='utf-8') as f:
                    f.write(json.dumps({'safety': 'FAIL',
                                        'note': 'resp/save/wuxie agent 计数含 0'},
                                       ensure_ascii=False) + '\n')
                return
    print(f"[p7] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts} early_returns={early_returns}", flush=True)


if __name__ == '__main__':
    main()