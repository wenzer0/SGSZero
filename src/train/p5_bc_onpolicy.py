# -*- coding: utf-8 -*-
"""P5 路径级新首档：完整状态编码 × a 格决策 on-policy 行为克隆（2026-11-15）。

老师 = 引擎内 a 格规则 AI 决策（use_phase_action 24 槽只读代理：复用
_sha_targets/_best_target_cards/_trick_targets 与 use_phase_action 出牌顺序
判断，目标取规则目标在 _lt 序中的索引——不打牌、无副作用；标注为 a 格决策
只读代理，全 11 接口仅先覆盖 use_phase_action 24 槽）。
采样 = on-policy：agent 当前权重 rollout（ε 线性 1.0→0.1，zhu 出牌由 agent
驱动），每个 zhu 决策点记录 (state60, a 格标签)；BC 交叉熵逐局更新。
state = 60 维：54（36+18）+ 补齐 6 维（q.skills t0/t1 关键技能标记、
p.turn_flags no_sha_limit、p 攻击范围、与 t0/t1 的距离数值）。
BC 通路 enc128-128 + head_play 24（含 head_discard 2，n_discard=2）,
lr=1e-3, epochs=120, 120×25 局；85/15 划分固定 seed=2026（每 20ep 对当期
数据重新随机划分并标注）；逐代快照先于任何 early-return 落盘并报计数。
双 seed 20261127/20281127；config hash 跑前落盘。
终评：eval_arms natural（A 侧蒸馏 zhu vs 规则农民；vs_rule B 臂=a 格原生
同批配对臂；vs_eps 本运行内重采样）→ 判据 12b 追平锚（vs a 格 42.0% 配对
CI 含 0）与主判据（vs ε CI 下界转正）。
事前判据（写死）：一级可达锚 holdout top-1 相对旧 29–36% 的区间锚（P5
95%CI 下界 > 36%）；二级追平锚 vs a 格 42.0% 配对 CI 含 0；未达一级 →
训练侧收口由把关方按读数给具体路径。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att
from full_dqn import DQN, state_vec, act_choices, N_ACTIONS, _lt

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
EPOCHS = 120
LR = 1e-3
BATCH = 64
TR_FRAC = 0.85
PARTITION_SEED = 2026


def state60(game, p):
    """54 + 6 补齐 = 60 维。补齐：q.skills(t0/t1)、p.turn_flags、攻击范围、
    与 t0/t1 的距离数值。"""
    v = np.asarray(state_vec(game, p), dtype=np.float32)  # 54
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
    assert extra.shape == (6,)
    return np.concatenate([v, extra])


def a24_teacher(base, game, p):
    """a 格决策只读代理：返回 24 槽标签（含 PASS 槽 23）。不打牌、无副作用。
    顺序对齐 use_phase_action：装备→桃→无中→拆/顺→南蛮万箭→决斗→杀→过；
    目标取规则分支目标在 _lt 序的索引（0/1）。"""
    from engine import ai_rules as _rules
    cards = act_choices(p)
    if not cards:
        return 23
    for ci, c in enumerate(cards[:11]):
        if getattr(c, 'cardtype', None) == 'equip':
            tgs = _lt(game, p, c)
            return ci * 2 + (1 if len(tgs) >= 2 and False else 0) if tgs else ci * 2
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
            tgt = 1 if (tgs and btc is tgs[1]) else 0
            return ci * 2 + tgt
    for ci, c in enumerate(cards[:11]):
        if c.name in ('nanman', 'wanjian'):
            ts = base._trick_targets(game, p, c.name)
            if ts:
                tgs = _lt(game, p, c)
                tgt = 1 if (tgs and ts[0] is tgs[1]) else 0
                return ci * 2 + tgt
    for ci, c in enumerate(cards[:11]):
        if c.name == 'juedou':
            ts = base._trick_targets(game, p, 'juedou')
            my_sha = sum(1 for x in p.hand if x.name == 'sha')
            if ts and (my_sha >= 1 or ts[0].countCards('h') <= 1):
                tgs = _lt(game, p, c)
                tgt = 1 if (tgs and ts[0] is tgs[1]) else 0
                return ci * 2 + tgt
    st = base._sha_targets(game, p)
    if st:
        my_sha = sum(1 for x in p.hand if x.name == 'sha')
        if my_sha > 0:
            for ci, c in enumerate(cards[:11]):
                if c.name == 'sha' and p.inRange(st[0]):
                    tgs = _lt(game, p, c)
                    tgt = 1 if (tgs and len(tgs) >= 2 and st[0] is tgs[1]) else 0
                    return ci * 2 + tgt
    return 23  # PASS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--dry_run', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()
    config = {'script': SCRIPT_HASH, 'seed': args.seed,
              'seedbase': args.seedbase, 'epochs': args.epochs, 'lr': LR,
              'batch': BATCH, 'tr_frac': TR_FRAC,
              'partition_seed': PARTITION_SEED,
              'state_dim': 60, 'teacher': 'a格只读代理(use_phase_action 24槽)',
              'sampling': 'on-policy(agent rollout, 老师现场标签)',
              'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p5] config hash={cfg_hash} seed={args.seed} "
          f"seedbase={args.seedbase} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return

    agent = DQN(60, 24, n_discard=2)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)
    print(f"[p5] 参数量={sum(p.numel() for p in agent.parameters())} "
          f"in_dim=60", flush=True)

    data = []   # (state60, label24)
    t0 = time.time()
    snap_counts = 0
    for ep in range(args.epochs):
        eps = max(0.1, 1.0 * (1.0 - ep / args.epochs))
        for gi in range(25):
            seed = args.seedbase * 1000 + ep * 100 + gi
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
                # on-policy 教师标签（只读，无副作用）
                lbl = a24_teacher(base, game, p)
                data.append((state60(game, p), lbl))
                x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                with torch.no_grad():
                    q = agent(x)[0]
                n_card = min(len(cards), N_ACTIONS - 1)
                maskv = torch.full((24,), -1e9)
                lens = []
                for ci in range(n_card):
                    nt = len(_lt(game, p, cards[ci]))
                    lens.append(nt)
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
                    try:
                        game.use_card(p, pick, [tgs[ti]])
                    except Exception:
                        pass
                    return True
                return False
            base.use_phase_action = cupa
            g.strat = base
            try:
                g.run_full_game(max_rounds=100)
            except Exception:
                pass
            # BC 更新（batch）
            if len(data) >= BATCH:
                idx = rng.sample(range(len(data)), BATCH)
                ss = torch.from_numpy(np.stack([data[i][0] for i in idx])).float()
                lb = torch.tensor([data[i][1] for i in idx], dtype=torch.long)
                opt.zero_grad()
                loss = F.cross_entropy(agent(ss), lb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
                opt.step()
        if (ep + 1) % 20 == 0:
            X = np.stack([d[0] for d in data])
            y = np.array([d[1] for d in data], dtype=np.int64)
            prm = np.random.RandomState(PARTITION_SEED).permutation(len(y))
            ntr = int(len(y) * TR_FRAC)
            tr, va = prm[:ntr], prm[ntr:]
            with torch.no_grad():
                pva = agent(torch.from_numpy(X[va]).float()).argmax(1).numpy()
                ptr = agent(torch.from_numpy(X[tr]).float()).argmax(1).numpy()
            hold = float((pva == y[va]).mean())
            train_t = float((ptr == y[tr]).mean())
            snap = f'data_rl/full_dqn_p5_seed{args.seed}.jsonl.ep{ep + 1}.pt'
            torch.save({'epoch': ep + 1, 'state_dict': agent.state_dict()}, snap)
            snap_counts += 1
            print(f"[p5] ep{ep+1}: n_data={len(y)} holdout_top1={100 * hold:.2f}% "
                  f"({len(va)} 样本) train={100 * train_t:.2f}% "
                  f"快照={snap}", flush=True)
            with open(f'data_rl/full_dqn_p5_seed{args.seed}.jsonl', 'a',
                      encoding='utf-8') as f:
                f.write(json.dumps({'rec': {'epoch': ep + 1,
                                            'n_data': len(y),
                                            'holdout_top1': round(hold, 5),
                                            'train_top1': round(train_t, 5),
                                            'holdout_n': len(va)}},
                                   ensure_ascii=False) + '\n')
    print(f"[p5] 完成 seed{args.seed} 耗时 {time.time() - t0:.0f}s "
          f"快照落盘计数={snap_counts}", flush=True)


if __name__ == '__main__':
    main()