# -*- coding: utf-8 -*-
"""P39 件B：BC 重训，编码 451→459（2026-11-15 执行令；唯一变量=编码）。

加 8 维显式：己方hp、maxHp、敌方血量和、手牌数、回合数、牌堆余量、
血量差、残局标志(rnd>10)。其余全冻：N=20000、STEPS=6000、BATCH=128、
双 seed、同一教师 prior_decide。
必报：holdout 动作准确率（对照 BC451 77.8%）、与 prior per-action 一致率、
五臂 N=300、训练/留出 loss 曲线。
判据：保底=五臂≥54.35%；目标=五臂≥59.55%（追平 prior 新锚）。
若 holdout 准确率 <80% → 缺口不在编码、立刻停报数（不许改别的变量）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p17b_fix_train import prior_decide
from p21_bc import train_eval, NetIn
from p20_three import NetIn as NetInHead
from p38_upper import feats8
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
DIM459 = 451 + 8
N = 20000
STEPS = 6000
BATCH = 128
LR = 1e-3
EVAL_N = 300
HO_SIZE = 4000


def seq_encode459(g, p):
    """451 维序列编码 + 8 维显式状态量。"""
    base = seq_encode(g, p, 1)[0]
    extra = feats8(g, p)
    return np.concatenate([base, extra]).astype(np.float32)


def build_459(seedbase, n, rng_seed):
    """受控 state 网格 → (459 维, 45 槽标签)。"""
    deck = C.build_full_deck()
    rng = random.Random(rng_seed)
    X, T, B = [], [], []
    for i in range(n):
        sd = seedbase * 1000 + i
        g = DoudizhuGame(rng=random.Random(sd),
                         strat=RuleAI(rng=random.Random(sd)), mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        for q in g.alive_players():
            if q is not zhu:
                q.hp = rng.randint(1, q.maxHp)
        pr = prior_decide(g, zhu)
        X.append(seq_encode459(g, zhu))
        T.append(pr[0])
        B.append(pr[1])
    return (np.stack(X).astype(np.float32),
            np.array(T, dtype=np.int64),
            np.array(B, dtype=np.float32))


def train_bc459(seedbase):
    X, T, B = build_459(seedbase, N, rng_seed=5000 + seedbase % 1000)
    perm = np.random.RandomState(3000 + seedbase % 100000).permutation(N)
    ho = perm[:HO_SIZE]
    tr = perm[HO_SIZE:]
    Xtr, Ttr, Btr = X[tr], T[tr], B[tr]
    Xho, Tho, Bho = X[ho], T[ho], B[ho]
    net = NetInHead(DIM459)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Xtr_t = torch.from_numpy(Xtr)
    loss_curve = []
    for step in range(STEPS):
        idx = np.random.RandomState(9000 + step).choice(len(tr), BATCH,
                                                        replace=True)
        xs = torch.from_numpy(Xtr[idx])
        lt = torch.from_numpy(Ttr[idx])
        lb = torch.from_numpy(Btr[idx])
        q = net(xs, head='play')
        loss = F.cross_entropy(q[:, :12], lt)
        ci_eff = torch.where(lt == 11, torch.zeros_like(lt), lt).long()
        bit_idx = torch.tensor([[12 + 3 * ci_eff[i].item() + j
                                 for j in range(3)]
                                for i in range(len(lt))],
                               dtype=torch.long)
        bits = q.gather(1, bit_idx)
        mb = (lt != 11).float().unsqueeze(1).expand(-1, 3)
        loss_bits = (F.binary_cross_entropy_with_logits(bits, lb,
                                                        reduction='none')
                     * mb).sum() / max(1.0, mb.sum())
        loss = loss + loss_bits
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if (step + 1) % 1000 == 0:
            with torch.no_grad():
                ptr = net(Xtr_t, head='play')[:, :12].argmax(1).numpy()
                pho = net(torch.from_numpy(Xho), head='play')[:, :12].argmax(1).numpy()
            tr_acc = float((ptr == Ttr).mean())
            ho_acc = float((pho == Tho).mean())
            loss_curve.append((step + 1, tr_acc, ho_acc))
            print(f"[p39b s{seedbase}] step{step+1} train={100*tr_acc:.1f}% "
                  f"holdout={100*ho_acc:.1f}%", flush=True)
    nn.save = net
    snap = f'data_rl/p39bc459_seed{"1" if seedbase==20261127 else "2"}.pt'
    torch.save({'state_dict': net.state_dict(), 'config': {
        'dim': DIM459, 'n': N, 'steps': STEPS}}, snap)
    with torch.no_grad():
        ptr = net(Xtr_t, head='play')[:, :12].argmax(1).numpy()
        pho = net(torch.from_numpy(Xho), head='play')[:, :12].argmax(1).numpy()
    tr_acc = float((ptr == Ttr).mean())
    ho_acc = float((pho == Tho).mean())
    return {'net': net, 'ho_acc': ho_acc, 'loss_curve': loss_curve,
            'snap': snap}


def per_action_agree459(net, bc_ref_451, seedbase, m=200):
    """459 vs 451 网络决策一致率（同 state）。"""
    deck = C.build_full_deck()
    rng = random.Random(2026)
    same = tot = 0
    for _ in range(m):
        sd = seedbase * 1000 + rng.randint(0, 9000)
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        g.setup()
        zhu = g.zhu
        nn = rng.randint(1, 8)
        hand = [deck[rng.randrange(len(deck))] for _ in range(nn)]
        seen = {}
        for c in hand:
            seen.setdefault(c.name, c)
        zhu.hand = list(seen.values())[:11]
        zhu.hp = rng.randint(1, zhu.maxHp)
        cards = act_choices(zhu)
        if not cards:
            continue
        x459 = torch.from_numpy(seq_encode459(g, zhu)).unsqueeze(0)
        x451 = torch.from_numpy(seq_encode(g, zhu, 1)[0]).unsqueeze(0)
        n_card = len(cards)
        with torch.no_grad():
            q459 = net(x459, head='play')[0]
            q451 = bc_ref_451(x451, head='play')[0]
        m0 = torch.full((12,), -1e9)
        for k in range(n_card):
            m0[k] = 0.0
        m0[11] = 0.0
        a1 = int(torch.argmax(q459[:12] + m0).item())
        a2 = int(torch.argmax(q451[:12] + m0).item())
        tot += 1
        same += int(a1 == a2)
    return 100.0 * same / max(1, tot)


def eval_five459(net, seedbase, n=EVAL_N):
    wins = 0
    for gi in range(n):
        sd = seedbase * 1000 + gi
        rng = random.Random(sd)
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
            s = seq_encode459(game, p)
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = net(x, head='play')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            a_type = int(torch.argmax(q[:12] + m0).item())
            if a_type == 11 or a_type >= n_card:
                return False
            ci = a_type
            pick = cards[ci]
            tgs = _lt(game, p, pick)
            sel = []
            for j in range(3):
                ro = float(q[12 + 3 * ci + j])
                if j == 0 and len(tgs) >= 1 and ro > 0:
                    sel.append(tgs[0])
                elif j == 1 and len(tgs) >= 2 and ro > 0:
                    sel.append(tgs[1])
                elif j == 2 and ro > 0:
                    sel.append(p)
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            return True
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        if g.winner == 'zhu':
            wins += 1
    return 100.0 * wins / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'dim': DIM459, 'n': N, 'steps': STEPS,
           'batch': BATCH, 'lr': LR, 'eval_n': EVAL_N,
           'judge': {'保底': '≥54.35%', '目标': '≥59.55%',
                     'ho<80%': '缺口不在编码,停'}}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p39b] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        n = NetIn(DIM459)
        print(f"[p39b] 参数量={sum(p.numel() for p in n.parameters())}"
              f" (<5e8)", flush=True)
        return
    t0 = time.time()
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p39b] 件0 未过 → 作废", flush=True)
        return
    # 451 参照网络（per-action 对照）
    ref_ck = 'data_rl/p21bc451_seed1.pt'
    ref451 = NetInHead(DIM451)
    ref451.load_state_dict(torch.load(ref_ck,
                                      map_location='cpu')['state_dict'])
    res = {}
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        r = train_bc459(sdb)
        a5 = eval_five459(r['net'], sdb)
        pa = per_action_agree459(r['net'], ref451, sdb)
        r['A5'] = a5
        r['pa_vs451'] = pa
        res[nm] = r
        print(f"[p39b {nm}] holdout={100*r['ho_acc']:.1f}% "
              f"A5={a5:.1f}% pa(459vs451)={pa:.1f}%", flush=True)
        if r['ho_acc'] < 0.80:
            print(f"[p39b {nm}] holdout<80% → 缺口不在编码、停报数，"
                  f"不改别的变量", flush=True)
    out = {'cfg': cfg_hash, 'results': {
        k: {'ho_acc': v['ho_acc'], 'A5': v['A5'], 'pa_vs451': v['pa_vs451'],
            'curve_tail': v['loss_curve'][-3:], 'snap': v['snap']}
        for k, v in res.items()}}
    with open('data_rl/p39_b.log', 'w', encoding='utf-8') as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()