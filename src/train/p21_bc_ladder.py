# -*- coding: utf-8 -*-
"""P21 通道 A 引擎三级门槛评估（451 维 BC）。

把 451 维 BC 训练后的网络落地引擎（zhu 单侧 play 接管，45 槽决策，
输入 = 实时 seq_encode 451 维）。同批 N=300 逐局配对：
  ① 追平 a 格 42.0/45.3%（配对 CI 含 0）
  ② 追平 prior 57.3/59.3%（配对 CI 含 0）
  ③ 超越 prior（配对 CI 下界 >0）—— 项目目标
  主判据 vs ε（本运行内重采）照报。
零训练、复用 ckpt；异常显式抛出；标准键序 2×2 + McNemar。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, _lt
from p21_common import seq_encode, DIM451
from p17b_fix_train import prior_decide
from p16_mt_net import PLAY_DIM
from p7_eval import run_rule, run_eps
from p20_three import NetIn, paired
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from p17b_residual import _sha_targets_approx

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]


def run_bc451(ckpt, seed, stats):
    sd = torch.load(ckpt, map_location='cpu')['state_dict']
    net = NetIn(DIM451)
    net.load_state_dict(sd)
    net.eval()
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
        s = seq_encode(game, p, 1)[0]
        x = torch.from_numpy(s).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='play')[0]
        n_card = len(cards)
        mask_type = torch.full((PLAY_DIM,), -1e9)
        for k in range(n_card):
            mask_type[k] = 0.0
        mask_type[11] = 0.0
        a_type = int(torch.argmax(q[:PLAY_DIM] + mask_type).item())
        if a_type == 11 or a_type >= n_card:
            return False
        ci = a_type
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        bits = []
        for j in range(3):
            val = 0.0
            if j == 0 and len(tgs) >= 1:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 1 and len(tgs) >= 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            elif j == 2:
                val = 1.0 if float(q[PLAY_DIM + 3 * ci + j]) > 0.0 else 0.0
            bits.append(val)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        try:
            game.use_card(p, pick, sel, as_card=pick)
        except Exception as e:
            stats['exc'] += 1
            raise
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def run_prior(seed):
    """prior_decide 单独回放（引擎内先验基线 57.3/59.3%）。"""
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
        pr = prior_decide(game, p)
        if pr is None:
            return False
        ci, bits = pr
        if ci == 11 or ci >= len(cards):
            return False
        pick = cards[ci]
        tgs = _lt(game, p, pick)
        sel = []
        if bits[0] and len(tgs) >= 1:
            sel.append(tgs[0])
        if bits[1] and len(tgs) >= 2:
            sel.append(tgs[1])
        if bits[2]:
            sel.append(p)
        game.use_card(p, pick, sel, as_card=pick)
        return True
    base.use_phase_action = cupa
    g.strat = base
    g.run_full_game(max_rounds=100)
    return int(g.winner == 'zhu')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--N', type=int, default=300)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N, 'ckpt': args.ckpt,
           'input': '451维实时seq_encode', 'action': '45槽',
           'ladder': ['①追平a格42.0/45.3(CI含0)', '②追平prior57.3/59.3',
                      '③超越prior(CI下界>0)'],
           'env_hash': '270fe99418e0'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    st = {'exc': 0}
    wa, wn, wp, wd = [], [], [], []
    eps_t = 0
    for gi in range(args.N):
        seed = args.seedbase * 1000 + gi
        wa.append(run_bc451(args.ckpt, seed, st))
        wn.append(run_rule(seed))
        wp.append(run_prior(seed))
        d, e = run_eps(seed, 0.2)
        wd.append(d)
        eps_t += e
    pa = paired(wa, wn, seed=7001)   # ① vs a格
    pp = paired(wa, wp, seed=7002)   # ②③ vs prior
    pe = paired(wa, wd, seed=7003)   # 主判据 vs ε
    out = []
    out.append(f"[P21 通道A 引擎三级门槛] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    out.append(f"  A=BC451 {100.0*sum(wa)/args.N:.1f}% a格="
               f"{100.0*sum(wn)/args.N:.1f}% prior="
               f"{100.0*sum(wp)/args.N:.1f}% ε={100.0*sum(wd)/args.N:.1f}%")
    out.append(f"  ① A vs a格: {pa['point']:+.1f}pt CI[{pa['ci'][0]:+.1f},"
               f"{pa['ci'][1]:+.1f}] 2×2(AA={pa['cnt'][0]},AB={pa['cnt'][1]},"
               f"BA={pa['cnt'][2]},BB={pa['cnt'][3]}) "
               f"McN={pa['mcnemar']:.3e} 追平(CI含0)="
               f"{'是' if pa['ci'][0] <= 0 <= pa['ci'][1] else '否'}")
    out.append(f"  ② A vs prior: {pp['point']:+.1f}pt CI[{pp['ci'][0]:+.1f},"
               f"{pp['ci'][1]:+.1f}] 2×2(AA={pp['cnt'][0]},AB={pp['cnt'][1]},"
               f"BA={pp['cnt'][2]},BB={pp['cnt'][3]}) "
               f"McN={pp['mcnemar']:.3e} 追平(CI含0)="
               f"{'是' if pp['ci'][0] <= 0 <= pp['ci'][1] else '否'} "
               f"超越(CI下界>0)={'是' if pp['ci'][0] > 0 else '否'}")
    out.append(f"  主判据 A vs ε: {pe['point']:+.1f}pt CI[{pe['ci'][0]:+.1f},"
               f"{pe['ci'][1]:+.1f}] 2×2(AA={pe['cnt'][0]},AB={pe['cnt'][1]},"
               f"BA={pe['cnt'][2]},BB={pe['cnt'][3]}) "
               f"McN={pe['mcnemar']:.3e} CI下界>0="
               f"{'是' if pe['ci'][0] > 0 else '否'} ε扰动={eps_t}")
    out.append(f"  异常={st['exc']}")
    text = "\n".join(out)
    with open(f'data_rl/p21a_ladder_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()