# -*- coding: utf-8 -*-
"""P12：P11 验收补齐（2026-11-15 把关方唯一动作；零训练、复用已落盘 ckpt）。

(1) P11 ep120 ckpt 在 P9 干净直驱三座位载体确定性 rollout（禁 ρ/包装）：
    终止四分类、决出率、reward 均/方差/正负、条件主胜（整数分母）、
    逐接口 agent 调用整数计数；与 P9、P10 并列成表（N=3000 与 P9 同批、
    P10 取同批 N=500 对照）。
(2) 同批 N=500 上 P11 vs P10 逐局「是否决出」配对（决定/未决定）：
    配对点差 CI（分叉 A 判据：P11 学生决出率相对 P10 配对 CI 下界>0）。
(3) 谱内 holdout top-1（在谱分布上切 85/15，与冻结集并列标注不换算）；
    同批 state 上 a 格老师动作 vs P11 学生 argmax 逐接口一致率
    （play/discard/resp/save/wuxie 分列；零额外对局：谱为确定性重生成，
    与 P11 已用谱逐位相同）。
判据（写死）：分叉 A 决出率显著高于 P10（配对 CI 下界>0）→ 把关方按读数
写死一档配置（P9 载体+P11 初始化+RL）直接启动；分叉 B 仍≈P10 → 训练侧
在该载体收口、把关方给项目级路径建议；中间态如实报数由把关方裁定。
本动作是最后一次补齐；读数交齐即收口，不派生新判别。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn.functional as F
from full_dqn import state_vec, act_choices, N_ACTIONS, _lt
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from p7_full_bc import FullBC, state60
from p11_spectrum_bc_clean import run_spectrum, four_class

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def run_rollout(net, seed, n_games):
    """P9 干净载体三座位 agent 驱动（5 头、无额外包装）确定性 rollout。"""
    out = []
    acts = {'resp': 0, 'save': 0, 'wuxie': 0, 'disc': 0, 'play': 0}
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
            acts['play'] += 1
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
            if len(getattr(p, 'hand', []) or []) > 0:
                hand = list(getattr(p, 'hand', []) or [])
                if hand:
                    x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = net(x, head='discard')[0]
                    act = int(torch.argmax(q).item())
                    pick = (hand[:min(num, len(hand))] if act == 0
                            else hand[-min(num, len(hand)):])
                    acts['disc'] += 1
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
            acts['resp'] += 1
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
            acts['save'] += 1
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
            acts['wuxie'] += 1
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
        out.append({'cls': four_class(g.winner, g), 'w': g.winner})
    return out, acts


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def ci_of(diffs, seed=5050):
    rng = random.Random(seed)
    n = len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--ckpt_p11', required=True)
    ap.add_argument('--ckpt_p10', required=True)
    ap.add_argument('--N', type=int, default=500)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seedbase': args.seedbase, 'N': args.N,
           'carrier': 'P9干净直驱三座位', 'eval': 'P11学生确定性rollout',
           'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    net11 = FullBC(60)
    net11.load_state_dict(torch.load(args.ckpt_p11,
                                     map_location='cpu')['state_dict'])
    net10 = FullBC(60)
    net10.load_state_dict(torch.load(args.ckpt_p10,
                                     map_location='cpu')['state_dict'])

    # (1) P11 学生 N=3000 并列表（同 P9/P10 刻度）
    row3, acts3 = run_rollout(net11, args.seedbase, 3000)
    cls3 = {}
    for r in row3:
        cls3[r['cls']] = cls3.get(r['cls'], 0) + 1
    rw3 = [1.0 if r['w'] == 'zhu' else (-1.0 if r['w'] == 'fan' else 0.0)
           for r in row3]
    dec3 = sum(1 for r in row3 if r['w'] in ('zhu', 'fan'))
    z3 = sum(1 for r in row3 if r['w'] == 'zhu')
    # (2) 同批 N=500 P11 vs P10 逐局决出配对
    o11, a11 = run_rollout(net11, args.seedbase, args.N)
    o10, a10 = run_rollout(net10, args.seedbase, args.N)
    d11 = [1 if r['w'] in ('zhu', 'fan') else 0 for r in o11]
    d10 = [1 if r['w'] in ('zhu', 'fan') else 0 for r in o10]
    diffs = [a - b for a, b in zip(d11, d10)]
    c10_ = sum(1 for a, b in zip(d11, d10) if a == 1 and b == 0)
    c01_ = sum(1 for a, b in zip(d11, d10) if a == 0 and b == 1)
    c11_ = sum(1 for a, b in zip(d11, d10) if a == 1 and b == 1)
    c00_ = args.N - c10_ - c01_ - c11_
    ci = ci_of(diffs, seed=6060)
    dec10 = 100.0 * sum(d10) / args.N
    dec11 = 100.0 * sum(d11) / args.N

    # (3) 谱内 holdout + 老师-学生一致率（谱为确定性重生成，与 P11 已用谱同）
    sB, data, _l = run_spectrum(args.seedbase, 3000, True)
    labs = {'play': [l for _, l in data['play']],
            'resp': [l for _, l in data['resp']],
            'save': [l for _, l in data['save']],
            'wuxie': [l for _, l in data['wuxie']],
            'discard': [l for _, l in data['discard']]}
    sts = {'play': [s for s, _ in data['play']],
           'resp': [s for s, _ in data['resp']],
           'save': [s for s, _ in data['save']],
           'wuxie': [s for s, _ in data['wuxie']],
           'discard': [s for s, _ in data['discard']]}
    agree = {}
    for h in ('play', 'discard', 'resp', 'save', 'wuxie'):
        if len(sts[h]) == 0:
            agree[h] = (0, 0)
            continue
        X = np.stack(sts[h])
        with torch.no_grad():
            prd = net11(torch.from_numpy(X).float(), head=h).argmax(1).numpy()
        acc = float((prd == np.array(labs[h])).mean())
        agree[h] = (int((prd == np.array(labs[h])).sum()), len(labs[h]))
    # 谱内 holdout top-1（play，85/15 固定 seed）
    Xp = np.stack(sts['play'])
    yp = np.array(labs['play'])
    perm = np.random.RandomState(2026).permutation(len(yp))
    va = perm[int(len(yp) * 0.85):]
    with torch.no_grad():
        pva = net11(torch.from_numpy(Xp[va]).float(), head='play') \
            .argmax(1).numpy()
    hold_top1 = float((pva == yp[va]).mean())

    rw3a = np.array(rw3)
    out = []
    out.append(f"[P12 P11验收补齐] seedbase={args.seedbase} cfg={cfg_hash}")
    out.append(f"  (1) P11学生 P9载体 N=3000: 四分类={json.dumps(cls3)} "
               f"决出率={100.0*dec3/3000:.1f}% reward均={rw3a.mean():+.3f} "
               f"方差={rw3a.var():.4f} 条件主胜={z3}/{dec3}="
               f"{100.0*z3/max(1,dec3):.1f}%")
    out.append(f"  并列 P9(a格)=100%/0.99/45.6% · P10(P7agent N=500)="
               f"2.4/1.2%/1.0-0.8%")
    out.append(f"  (2) 同批 N={args.N} P11 vs P10 逐局决出配对：P11决出率"
               f"={dec11:.1f}% vs P10={dec10:.1f}% 点差="
               f"{100.0*(c10_-c01_)/args.N:+.1f}pt CI[{ci[0]:+.1f},"
               f"{ci[1]:+.1f}] 2×2(AA={c11_},AB={c10_},BA={c01_},BB={c00_}) "
               f"McNemar={mcnemar_p(c10_,c01_):.3e}")
    out.append(f"  分叉A判据（相对 P10 配对 CI 下界>0）="
               f"{'成立' if ci[0] > 0 else '不成立'}")
    out.append(f"  (3) 谱内 holdout top-1（play, 85/15, n={len(va)}）="
               f"{100*hold_top1:.1f}%（与冻结集并列标注、禁止换算）")
    out.append(f"      老师-学生逐接口一致率(整数分母)：play "
               f"{agree['play'][0]}/{agree['play'][1]}="
               f"{100*agree['play'][0]/max(1,agree['play'][1]):.1f}% · "
               f"discard {agree['discard'][0]}/max(1,{agree['discard'][1]}) · "
               f"resp {100*agree['resp'][0]/max(1,agree['resp'][1]):.1f}% · "
               f"save {100*agree['save'][0]/max(1,agree['save'][1]):.1f}% · "
               f"wuxie {100*agree['wuxie'][0]/max(1,agree['wuxie'][1]):.1f}%")
    out.append(f"  (4) 逐接口 agent 调用计数（N=3000）：resp/save/wuxie"
               f"/disc/play = {acts3['resp']}/{acts3['save']}/"
               f"{acts3['wuxie']}/{acts3['disc']}/{acts3['play']}")
    text = "\n".join(out)
    with open(f'data_rl/p12_accept_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)


if __name__ == '__main__':
    main()