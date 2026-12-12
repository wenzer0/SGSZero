# -*- coding: utf-8 -*-
"""新路径首档：同源对抗相对强度（2026-11-15 把关方裁定项目级路径建议 + 唯一落地动作）。

旧线收口（裁定 14）：完整规则集 270fe99418e0 下 13 档「固定强对手尺 + 换可控维度」
已耗尽（P13εfix 补齐信号密度后主胜仍 9.3/10.0%，vs ε −19.7/−22.3pt）。
主判据（vs ε 配对差 CI 下界转正）不变、照报不改；本档为并行新增尺，回答
「agent 相对规则基线在同源载体/同一批牌/座位轮换下的相对胜率」。

载体 = P9 已验证干净直驱三座位（禁 ρ 熵化/包装）；零训练、不新采样牌批、
不改权重、不调超参。四臂：
  1. P13εfix ep120（FullBC 5 头 ckpt，两 seed）
  2. P11 ep120（FullBC 5 头 ckpt，两 seed）
  3. a 格规则策略（RuleAI 原生）
  4. ε 扰动策略（RuleAI 三座位、zhu 出牌 ε=0.2 扰动，本运行内重采计数）
成对对抗 = 六对全部（C(4,2)），每对同批 N=300/seedbase：
  局 A：X 坐主公位（身份 zhu、5 接口全接 X 臂），Y 坐反贼位（接管 Y 臂）
  局 B：Y 坐主公位、X 坐反贼位（座位轮换，抵消 2v1 不平衡）
  配对单元 = 同 seed（同起始发牌/选将），逐局配对 = 主公方胜：
    x[i] = 局A winner=='zhu'（X 主公胜）
    y[i] = 局B winner=='zhu'（Y 主公胜）
  2×2(AA=两主全胜, AB=X主胜Y主负, BA=X主负Y主胜, BB=两主全负)
  点差 = (AB−BA)/N = P(X当主公胜) − P(Y当主公胜)（座位轮换后相对强度）
  bootstrap CI + McNemar 精确 p；逐臂四分类整数与决出率分列局A/局B。
主要读对：P13εfix vs a格、P11 vs a格（agent 相对规则基线）。
(b) 段逐代五臂曲线（ep20..ep120）由 p14_curves_fivearms.py 提供。
(c) 段 winner 数组 hash 绑定（P13εfix ep120 vs P11 ep120 五臂 A 臂、
    随档保留、不作闸门）由 p14_curves_fivearms.py 提供。
config hash 跑前落盘；输出独立文件名。
"""
import argparse, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from full_dqn import act_choices, N_ACTIONS, _lt
from p7_full_bc import FullBC, state60
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
ENV_HASH = '270fe99418e0'


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p_ge = sum(math.comb(n, k) * 0.5 ** n for k in range(b, n + 1))
    if b == 0:
        p_ge = 0.5 ** n
    p_le = sum(math.comb(n, k) * 0.5 ** n for k in range(0, b + 1))
    return min(1.0, 2 * min(p_ge, p_le))


def ci_of(diffs, seed=1111):
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / n for _ in range(4000))
    return [100.0 * bs[100], 100.0 * bs[3900]]


def four_class(w, g):
    if w == 'fan':
        return '主公被击破'
    if w == 'zhu':
        return '同阵营被击破'
    if len(g.pile) == 0 and getattr(g, 'pile', None) is not None:
        return '牌堆耗尽'
    return '回合上限'


def make_handlers(base, kind, net=None, eps=0.2, rng=None):
    """给定 RuleAI base，返回该臂 5 接口处理器 dict 与 ε 扰动计数列表。
    kind: 'rule'(原生) | 'eps'(原生+zhu 出牌 ε 扰动) | 'net'(5 头全接管)。
    返回 (handlers, eps_cnt)，eps_cnt 为 [0]（eps 臂）或 None。"""
    og_use, og_disc = base.use_phase_action, base.choose_discard
    og_r, og_s, og_w = base.respond, base.save, base.wuxie
    if kind == 'rule':
        return {'use': og_use, 'disc': og_disc, 'resp': og_r,
                'save': og_s, 'wuxie': og_w}, None
    if kind == 'eps':
        cnt = [0]

        def u(game, p):
            if p.identity == 'zhu' and len(getattr(p, 'hand', []) or []) > 0:
                cards = act_choices(p)
                if cards and rng.random() < eps:
                    cnt[0] += 1
                    pick = rng.choice(cards)
                    tgs = _lt(game, p, pick)
                    if tgs:
                        try:
                            game.use_card(p, pick, [tgs[0]])
                            return True
                        except Exception:
                            pass
            return og_use(game, p)
        return {'use': u, 'disc': og_disc, 'resp': og_r, 'save': og_s,
                'wuxie': og_w}, cnt

    # kind == 'net'：5 头全接管（P9 干净直驱三座位定义）
    def cupa(game, p):
        if len(getattr(p, 'hand', []) or []) == 0:
            return og_use(game, p)
        cards = act_choices(p)
        if not cards:
            return og_use(game, p)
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

    def adisc(self, game, p, num, area='h', prompt=''):
        if len(getattr(p, 'hand', []) or []) > 0:
            hand = list(getattr(p, 'hand', []) or [])
            if hand:
                x = torch.from_numpy(state60(game, p)).unsqueeze(0)
                with torch.no_grad():
                    q = net(x, head='discard')[0]
                act = int(torch.argmax(q).item())
                pick = (hand[:min(num, len(hand))] if act == 0
                        else hand[-min(num, len(hand)):])
                for c in pick:
                    p.hand.remove(c)
                    p.discard.append(c)
                return pick
        return og_disc(game, p, num, area, prompt)

    def aresp(self, game, p, card_spec, prompt='', evt='respond'):
        x = torch.from_numpy(state60(game, p)).unsqueeze(0)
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

    def asave(self, game, savior, dying):
        x = torch.from_numpy(state60(game, savior)).unsqueeze(0)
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

    def awuxie(self, game, p, ev):
        x = torch.from_numpy(state60(game, p)).unsqueeze(0)
        with torch.no_grad():
            q = net(x, head='wuxie')[0]
        if int(torch.argmax(q).item()) == 1:
            for c in list(getattr(p, 'hand', []) or []):
                if c.name == 'wuxie':
                    p.hand.remove(c)
                    game.discard.append(c)
                    return True
        return False

    return {'use': cupa, 'disc': adisc.__get__(base, type(base)),
            'resp': aresp.__get__(base, type(base)),
            'save': asave.__get__(base, type(base)),
            'wuxie': awuxie.__get__(base, type(base))}, None


def bind_dup(base, hz, hf, key):
    """按 p.identity 分流（zhu→hz，fan→hf）。"""
    hz_m, hf_m = hz[key], hf[key]

    def d_disc(self, game, p, num, area='h', prompt=''):
        f = hz_m if p.identity == 'zhu' else hf_m
        return f(game, p, num, area, prompt)

    def d_resp(self, game, p, card_spec, prompt='', evt='respond'):
        f = hz_m if p.identity == 'zhu' else hf_m
        return f(game, p, card_spec, prompt, evt)

    def d_save(self, game, savior, dying):
        f = hz_m if savior.identity == 'zhu' else hf_m
        return f(game, savior, dying)

    def d_wuxie(self, game, p, ev):
        f = hz_m if p.identity == 'zhu' else hf_m
        return f(game, p, ev)

    return {'disc': d_disc.__get__(base, type(base)),
            'resp': d_resp.__get__(base, type(base)),
            'save': d_save.__get__(base, type(base)),
            'wuxie': d_wuxie.__get__(base, type(base))}[key]


def play_seed(seed, arm_z, arm_f, nets):
    """一局：arm_z 处理器管主公位、arm_f 管反贼位。
    返回 (winner, game, eps_cnt_sum)。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    hz, ez = make_handlers(base, ARM_KIND[arm_z], nets.get(arm_z), rng=rng)
    hf, ef = make_handlers(base, ARM_KIND[arm_f], nets.get(arm_f), rng=rng)
    base.use_phase_action = (lambda game, p:
                             (hz if p.identity == 'zhu' else hf)['use']
                             (game, p))
    base.choose_discard = bind_dup(base, hz, hf, 'disc')
    base.respond = bind_dup(base, hz, hf, 'resp')
    base.save = bind_dup(base, hz, hf, 'save')
    base.wuxie = bind_dup(base, hz, hf, 'wuxie')
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    e = (ez[0] if ez is not None else 0) + (ef[0] if ef is not None else 0)
    return g.winner, g, e


def load_nets(seed):
    nets = {}
    nets['P13εfix'] = FullBC(60)
    nets['P13εfix'].load_state_dict(torch.load(
        f'data_rl/full_dqn_p13epsfix_seed{seed}.jsonl.ep120.pt',
        map_location='cpu')['state_dict'])
    nets['P11'] = FullBC(60)
    nets['P11'].load_state_dict(torch.load(
        f'data_rl/full_dqn_p11_seed{seed}.jsonl.ep120.pt',
        map_location='cpu')['state_dict'])
    return nets


ARM_KIND = {'P13εfix': 'net', 'P11': 'net', 'a格': 'rule', 'ε': 'eps'}
ARMS = ['P13εfix', 'P11', 'a格', 'ε']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--N', type=int, default=300)
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    pairs = [(ARMS[i], ARMS[j]) for i in range(len(ARMS))
             for j in range(i + 1, len(ARMS))]
    cfg = {'script': SCRIPT_HASH, 'seed': args.seed,
           'seedbase': args.seedbase, 'N': args.N,
           'carrier': 'P9干净直驱三座位(禁ρ/包装)', 'env_hash': ENV_HASH,
           'method': '同源对抗·成对·座位轮换(局A/B同seed)',
           'pair_unit': '主公方胜逐局配对 x=局A zhu胜 / y=局B zhu胜',
           'point': 'P(X当主公胜)−P(Y当主公胜)',
           'arms': ARMS, 'pairs': [f'{a}|{b}' for a, b in pairs],
           'main_pair': 'P13εfix|a格 与 P11|a格（agent相对规则基线）',
           'note': '主判据不变照报不改；本档为新尺、不推翻历史读数'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    out = []
    out.append(f"[同源对抗·新路径首档] seedbase={args.seedbase} N={args.N} "
               f"cfg={cfg_hash}")
    if args.dry_run:
        print(out[0])
        return
    nets = load_nets(args.seed)
    for a, b in pairs:
        x = []   # 局A 主公方(=a)胜
        y = []   # 局B 主公方(=b)胜
        clsA = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
        clsB = {'主公被击破': 0, '同阵营被击破': 0, '回合上限': 0, '牌堆耗尽': 0}
        eA = eB = 0
        for gi in range(args.N):
            seed = args.seedbase * 1000 + gi
            wa, ga, ea = play_seed(seed, a, b, nets)
            wb, gb, eb = play_seed(seed, b, a, nets)
            x.append(1 if wa == 'zhu' else 0)
            y.append(1 if wb == 'zhu' else 0)
            clsA[four_class(wa, ga)] += 1
            clsB[four_class(wb, gb)] += 1
            eA += ea
            eB += eb
        c11 = sum(1 for u, v in zip(x, y) if u == 1 and v == 1)
        c10 = sum(1 for u, v in zip(x, y) if u == 1 and v == 0)
        c01 = sum(1 for u, v in zip(x, y) if u == 0 and v == 1)
        c00 = args.N - c11 - c10 - c01
        diffs = [u - v for u, v in zip(x, y)]
        ci = ci_of(diffs, seed=3000 + args.seedbase % 1000)
        pt = 100.0 * (c10 - c01) / args.N
        decA = 100.0 * (clsA['主公被击破'] + clsA['同阵营被击破']) / args.N
        decB = 100.0 * (clsB['主公被击破'] + clsB['同阵营被击破']) / args.N
        out.append(f"  [{a} vs {b}] 配对点差({a}主公 vs {b}主公)="
                   f"{pt:+.1f}pt CI[{ci[0]:+.1f},{ci[1]:+.1f}] "
                   f"2×2(AA={c11},AB={c10},BA={c01},BB={c00}) "
                   f"McNemar={mcnemar_p(c10, c01):.3e} "
                   f"| {a}主胜={100.0*sum(x)/args.N:.1f}% "
                   f"{b}主胜={100.0*sum(y)/args.N:.1f}%")
        out.append(f"      局A({a}主公)四分类={json.dumps(clsA)} 决出率="
                   f"{decA:.1f}%")
        out.append(f"      局B({b}主公)四分类={json.dumps(clsB)} 决出率="
                   f"{decB:.1f}%")
        if 'ε' in (a, b):
            out.append(f"      ε扰动实际={eA + eB}（本运行内重采）")
    text = "\n".join(out)
    with open(f'data_rl/p14_samesource_arena_{args.seedbase}.log', 'w',
              encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH}")


if __name__ == '__main__':
    main()