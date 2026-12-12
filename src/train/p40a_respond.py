# -*- coding: utf-8 -*-
"""P40 件A：respond 接口杠杆直测（决定性、零成本、N=300 同 seed）。

三臂只用 respond 不同，其余全冻（use_phase_action 仍用 BC451）：
  ① respond = RuleAI 原生（现基线 52.3/58.3%）
  ② respond = 总是出闪/杀（need 匹配即有则必出）
  ③ respond = 从不出闪/杀（need 匹配也返回 False）
报三臂胜率 + 配对 bootstrap CI + McNemar 精确 p + 2×2 附键名。
判据：②−① 或 ③−① 的 |Δ|≥3pt 且 CI 不含 0 → 该接口有杠杆、进件B；
      |Δ|<2pt → 换测 choose_discard / save；
      全部 <2pt → 单接口杠杆假设整体否证、停手报数。
结构依据：engine/ai.py 11 个决策方法、agent 只 hook use_phase_action。
件C/D：一致率双口径（合成 96.08 vs 真实 78.16）；对照臂净位移 L2
（打乱 6.73 / +A 9.71 / −A 10.98 引用）。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p16_mt_net import PLAY_DIM
from p32_vd_awr import NetVD
from p38_upper import feats8
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N = 300


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n > 300:
        from math import erfc, sqrt
        d = abs(b - c) - 1.0
        return min(1.0, erfc(sqrt(d * d / n / 2.0)))
    pg = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    pl = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(pg, pl))


def paired_full(wa, wb, seed=7000):
    n = len(wa)
    c10 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 0)
    c01 = sum(1 for u, v in zip(wa, wb) if u == 0 and v == 1)
    c11 = sum(1 for u, v in zip(wa, wb) if u == 1 and v == 1)
    c00 = n - c10 - c01 - c11
    rng = random.Random(seed)
    diffs = [u - v for u, v in zip(wa, wb)]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n
                for _ in range(4000))
    return {'pt': 100.0 * (c10 - c01) / n,
            'ci': [100.0 * bs[100], 100.0 * bs[3900]],
            'cnt': (c11, c10, c01, c00), 'mcn': mcnemar_p(c10, c01)}


def make_bc451(seedbase):
    ck = f'data_rl/p21bc451_seed{"1" if seedbase==20261127 else "2"}.pt'
    _sd = torch.load(ck, map_location='cpu')['state_dict']
    net = NetVD(DIM451)
    sd2 = {k: v for k, v in _sd.items()
           if k.startswith('enc.') or k.startswith('policy.')}
    sd2['policy.weight'] = _sd['head.weight']
    sd2['policy.bias'] = _sd['head.bias']
    net.load_state_dict(sd2, strict=False)
    return net


def run_game(sd, bc_net, respond_mode):
    """respond_mode: 'rule'|'always'|'never'。use_phase_action = BC451。
    rule 臂完全不碰 respond/aggression（干净基线=历史五臂）；always/never
    只覆盖 respond（sha/shan 有则必出 / 一律不出）。"""
    rng = random.Random(sd)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og_respond = base.respond

    def respond(game, p, card_spec, prompt='', evt='respond'):
        if respond_mode == 'rule':
            return og_respond(game, p, card_spec, prompt, evt)
        need = card_spec.get('name')
        from engine import skills as S
        if respond_mode == 'always':
            if need in ('shan', 'sha'):
                combo = base._find_card_or_view(game, p, need)
                if combo is not None:
                    phys, virt = combo
                    if virt is None:
                        p.hand.remove(phys[0])
                        game.discard.append(phys[0])
                        p.recordRespond(phys[0])
                    else:
                        S.consume_view(game, p, phys)
                        p.recordRespond(virt)
                    game.lost_hand_card(p)
                    base._record_respond(game, p, True, evt=evt)
                    return True
            return False
        # never
        return False

    def use_phase(game, p):
        if p.identity != 'zhu':
            return og_use(game, p)
        if len(getattr(p, 'hand', []) or []) == 0:
            return og_use(game, p)
        cards = act_choices(p)
        if not cards:
            return og_use(game, p)
        s = seq_encode(game, p, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = bc_net(x, head='policy')[0]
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
    og_use = base.use_phase_action
    base.respond = respond
    base.use_phase_action = use_phase
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N': N,
           'notes': '件A respond三臂(rule/always/never); 判据 |Δ|≥3pt且CI不含0→'
                    '有杠杆; <2pt→换测discard/save; 全<2→接口杠杆否证'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p40a] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    out = []
    for sdb, nm in ((20261127, 's1'), (20281127, 's2')):
        bc = make_bc451(sdb)
        wins = {}
        for mode in ('rule', 'always', 'never'):
            w = []
            for gi in range(N):
                sd = sdb * 1000 + gi
                w.append(run_game(sd, bc, mode))
            wins[mode] = w
            out.append(f"[件A {nm} respond={mode}] 主胜="
                       f"{100*sum(w)/N:.1f}% ({sum(w)}/{N})")
        pa = paired_full(wins['always'], wins['rule'], seed=7100 + sdb % 1000)
        pn = paired_full(wins['never'], wins['rule'], seed=7200 + sdb % 1000)
        out.append(f"[件A {nm} ②always−①rule] Δ={pa['pt']:+.1f}pt "
                   f"CI[{pa['ci'][0]:+.1f},{pa['ci'][1]:+.1f}] "
                   f"2×2({pa['cnt'][0]},{pa['cnt'][1]},{pa['cnt'][2]},"
                   f"{pa['cnt'][3]}) McN={pa['mcn']:.3e}")
        out.append(f"[件A {nm} ③never−①rule] Δ={pn['pt']:+.1f}pt "
                   f"CI[{pn['ci'][0]:+.1f},{pn['ci'][1]:+.1f}] "
                   f"2×2({pn['cnt'][0]},{pn['cnt'][1]},{pn['cnt'][2]},"
                   f"{pn['cnt'][3]}) McN={pn['mcn']:.3e}")
        print(f"[p40a {nm}] rule={100*sum(wins['rule'])/N:.1f}% "
              f"always={100*sum(wins['always'])/N:.1f}% "
              f"never={100*sum(wins['never'])/N:.1f}% "
              f"Δa={pa['pt']:+.1f} Δn={pn['pt']:+.1f}", flush=True)
    text = "\n".join(out)
    with open('data_rl/p40_a.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()