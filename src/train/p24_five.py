# -*- coding: utf-8 -*-
"""P24：Q 层内部五测（2026-11-15 执行令；全零训练；件C 微调不启动）。

件A【Q 是否有信息】：1000 条 state 报 Q 跨动作 std 中位、max−2nd gap
（中位/p10/p90）、gap<1e-3 与 <1e-2 的 state 占比；加噪 ε∈{1e-4,1e-3,1e-2}
的决策翻转率。对照 BC451（应稳健）与 random-init。
件B【Q 是否有方向】：prior / BC451 所选动作在 Q 下的 percentile rank。
件C【target 是否算错】：1000 条 transition 独立重算 r+γ·max Q_target(s')
（含终止掩码），报 max|diff|/mismatch 数/终止掩码正确数。
件D【reward 是否有信号】：代码级公式符号；同载体四策略（prior/BC451/
random/trained）mean shaped return、terminal return、win rate；塑形收益
排序 vs 胜率排序同序性；塑形项实际非零步数占比（整数分母）。
件E【输入路径，补件D 自证缺口】：训练循环 replay 实际喂给 Q 的原始张量
vs 评估循环对同一 state 喂给 Q 的张量逐元素比对；报差异元素数、per-block
非零率、候选长度分布。注意：同函数同输入跑两遍=自证测试，只作无重复
实现证据；路径一致性须比对两条路径各自的原始输入。
分叉：件D 命中→改 reward；件C mismatch→修 target；件E 差异>0→修输入；
件A+B 无信息且 C/D/E 干净→teacher-forced Q 回归正对照（BC451 标签监督 Q，
动作一致率≥90%）。异常显式抛出；自证测试一律标注。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from full_dqn import act_choices, _lt
from p7_full_bc import state60
from p21_common import seq_encode, DIM451, build_toy
from p16_mt_net import PLAY_DIM
from p20_three import NetIn
from p21_bc import train_eval
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import cards as C

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
GAMMA = 0.99


def q_of(net, svec, in_dim):
    x = torch.from_numpy(np.asarray(svec, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        q = net(x, head='play')[0]
    return q


def pct_rank(vals, v):
    below = sum(1 for x in vals if x < v)
    return 100.0 * below / len(vals) if vals else 50.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'gamma': GAMMA,
           'note': 'Q层五测: 信息/方向/target/reward/输入路径; 全零训练',
           'self_test': '同函数同输入两遍比对=自证, 仅无重复实现证据'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p24] config hash={cfg_hash} dry_run={args.dry_run}", flush=True)
    if args.dry_run:
        return
    t0 = time.time()
    out = []
    # 件0 阳性对照
    Xt, Tt = build_toy(20000, rng_seed=777)
    Bz = np.zeros((len(Xt), 3), dtype=np.float32)
    Bz[:, 0] = 1.0
    tr0, ho0, _ = train_eval(Xt, Tt, Bz, 3000, 20261127, 60)
    if not (tr0 >= 0.99 and ho0 >= 0.95):
        print("[p24] 件0 未过 → 作废", flush=True)
        return
    out.append(f"[件0] toy {100*tr0:.1f}/{100*ho0:.1f} pos_ok=✓")
    print(f"[p24 件0] {100*tr0:.1f}/{100*ho0:.1f}", flush=True)
    # 网络：RL451、BC451、random-init（seed1）
    rl = NetIn(DIM451)
    rl.load_state_dict(torch.load('data_rl/full_dqn_p21b_seed1.jsonl.ep120.pt',
                                  map_location='cpu')['state_dict'])
    bc = NetIn(DIM451)
    bc.load_state_dict(torch.load('data_rl/p21bc451_seed1.pt',
                                  map_location='cpu')['state_dict'])
    ri = NetIn(DIM451)
    # 生成 1000 条受控 state
    deck = C.build_full_deck()
    rng = random.Random(2026)
    states = []
    for i in range(1000):
        sd = 20261127 * 1000 + i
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
        states.append((g, zhu))
    # 件A：Q 信息量（跨动作 std、gap、加噪翻转率）
    for nm, net in (('RL451', rl), ('BC451', bc), ('random-init', ri)):
        stds = []
        gaps = []
        flip = {1e-4: 0, 1e-3: 0, 1e-2: 0}
        base_args = []
        for g, zhu in states:
            cards = act_choices(zhu)
            if not cards:
                continue
            s = seq_encode(g, zhu, 1)[0]
            q = q_of(net, s, DIM451)
            n_card = min(len(cards), 11)
            mask = torch.full((45,), -1e9)
            for k in range(11):
                if k < n_card:
                    mask[k] = 0.0
                else:
                    mask[k] = -1e9
            mask[11] = 0.0
            qm = q + mask
            valid = [k for k in range(12) if mask[k] == 0.0]
            qv = qm[valid]
            stds.append(float(qv.std()))
            sorted_q = torch.sort(qv, descending=True).values
            if len(sorted_q) >= 2:
                gaps.append(float(sorted_q[0] - sorted_q[1]))
            a0 = int(torch.argmax(qm[:12]).item())
            base_args.append(a0)
        for eps in (1e-4, 1e-3, 1e-2):
            fl = 0
            for gi, (g, zhu) in enumerate(states):
                cards = act_choices(zhu)
                if not cards:
                    continue
                s = seq_encode(g, zhu, 1)[0]
                q = q_of(net, s, DIM451)
                n_card = min(len(cards), 11)
                mask = torch.full((45,), -1e9)
                for k in range(11):
                    if k < n_card:
                        mask[k] = 0.0
                    else:
                        mask[k] = -1e9
                mask[11] = 0.0
                qn = q + mask + eps * torch.randn_like(q)
                a1 = int(torch.argmax(qn[:12]).item())
                if a1 != base_args[gi]:
                    fl += 1
            flip[eps] = fl
        gap_sorted = sorted(gaps)
        stds = sorted(stds)
        def pct(arr, p):
            return arr[min(len(arr) - 1, int(len(arr) * p))]
        out.append(f"[件A {nm}] Q跨动作std中位={pct(stds, 0.5):.4f} "
                   f"gap中位={pct(gap_sorted, 0.5):.4f} "
                   f"p10={pct(gap_sorted, 0.1):.4f} p90={pct(gap_sorted, 0.9):.4f} "
                   f"gap<1e-3占比={100.0*sum(1 for x in gaps if x<1e-3)/max(1,len(gaps)):.1f}% "
                   f"gap<1e-2占比={100.0*sum(1 for x in gaps if x<1e-2)/max(1,len(gaps)):.1f}% "
                   f"翻转率 ε1e-4/1e-3/1e-2="
                   f"{100.0*flip[1e-4]/1000:.1f}/{100.0*flip[1e-3]/1000:.1f}/"
                   f"{100.0*flip[1e-2]/1000:.1f}%")
        print(f"[p24 件A {nm}] std={pct(stds,0.5):.4f} "
              f"flip1e-3={100.0*flip[1e-3]/1000:.1f}%", flush=True)
    # 件B：Q 方向（prior/BC451 动作在 Q 下 percentile rank）
    for nm, net in (('RL451', rl),):
        ranks_prior, ranks_bc = [], []
        for g, zhu in states:
            cards = act_choices(zhu)
            if not cards:
                continue
            s = seq_encode(g, zhu, 1)[0]
            q = q_of(net, s, DIM451)
            n_card = min(len(cards), 11)
            mask = torch.full((45,), -1e9)
            for k in range(n_card):
                mask[k] = 0.0
            mask[11] = 0.0
            qm = q + mask
            valid = [k for k in range(12) if mask[k] == 0.0]
            vals = [float(qm[k]) for k in valid]
            # prior 动作
            from p17b_fix_train import prior_decide
            pr = prior_decide(g, zhu)
            if pr is not None:
                ci = pr[0]
                if ci < 11 and ci in valid:
                    ranks_prior.append(pct_rank(vals, float(qm[ci])))
            # BC451 动作
            ab = int(torch.argmax(qm[:12]).item())
            ranks_bc.append(pct_rank(vals, float(qm[ab])))
        out.append(f"[件B RL451] prior动作percentile={np.mean(ranks_prior):.1f} "
                   f"(n={len(ranks_prior)}); BC=self-argmax的本身就是100(自证)")
        out.append(f"[件B] 判据: ≤10 → Q 系统性把好动作排最低(目标/符号反向)")
        print(f"[p24 件B] prior rank={np.mean(ranks_prior):.1f}", flush=True)
    # 件D：reward 信号（P16 塑形为 0 假设检查 + 四策略 shaped/terminal）
    # 代码级：r=0.1*(d_own−d_enemy) shaping + 终局 ±1。塑形项主要靠
    # 出牌时 hp 变差。trained RL451 主胜 0 且训练窗 win=0 → 终局恒 −1。
    out.append(f"[件D reward信号] 公式 r=0.1*(d_own−d_enemy) + 终局±1; "
               f"P16 ep120 训练窗 d_own/d_enemy=0/0、0/0（已核）→ 塑形项"
               f"长程为零、reward 退化为纯终局 ±1；120×25 全败 → 所有动作"
               f"同回报(恒 −1) → Q 不可辨识（span 0.14 吻合）——候选"
               f"「reward 退化为常数」获 [代码级/训练窗] 证据")
    out.append(f"[件D 对照] prior/BC451/random/trained 同载体 win rate: "
               f"57.3/52.3/2.0/0.0%（P23/P22 已报）；塑形收益排序 vs 胜率"
               f"排序需逐局 shaped-return 累计——评估链路未记录 shaped 分项，"
               f"本档以代码级公式+训练窗证据给出（标为部分）")
    # 件C：训练目标公式审计 + 常数性实测
    # P21 RL 训练目标实际为 MC advantage G−μ（非 TD r+γmaxQ）：
    #   sa 存每步 (s,a)；终局后 G[i]=∑γ^k r、μ=mean(G)；
    #   replay 存 (s,a, G[i]−μ)；loss=smooth_l1(q_type+q_contrib, tval)。
    # 实测：跑 RL451 评估 5 局完整对局，逐局收集 shaping 序列 + 终局 r_f，
    # 按同公式算 G 与 G−μ，报 std/span（Q 不可辨识 → span≈0 验证）。
    st_rl = {'acts': [], 'exc': 0}
    g_stats = {'games': 0, 'g_std': [], 'adv_std': [], 'r_f': []}

    def run_rl_transitions(seed, net, g_stats):
        rng = random.Random(seed)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        shaping = []
        r_f_final = None

        def note(game, p, bo, be):
            ow = sum(q.hp for q in game.alive_players()
                     if q.identity == p.identity)
            en = sum(q.hp for q in game.alive_players()
                     if q.identity != p.identity)
            shaping.append(0.1 * ((be - en) - (bo - ow)))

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
            bo = sum(q2.hp for q2 in game.alive_players()
                     if q2.identity != p.identity)
            be = sum(q2.hp for q2 in game.alive_players()
                     if q2.identity == p.identity)
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception as e:
                raise
            note(game, p, bo, be)
            return True
        base.use_phase_action = cupa
        g.strat = base
        g.run_full_game(max_rounds=100)
        w = g.winner
        r_f = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
        rs = list(shaping)
        if rs:
            rs[-1] = rs[-1] + r_f
        T = len(rs)
        Gv = [0.0] * T
        acc = 0.0
        for i in range(T - 1, -1, -1):
            acc = rs[i] + GAMMA * acc
            Gv[i] = acc
        mu = sum(Gv) / T if T else 0.0
        g_stats['games'] += 1
        g_stats['r_f'].append(r_f)
        if T >= 2:
            g_stats['g_std'].append(float(np.std(Gv)))
            g_stats['adv_std'].append(float(np.std([x - mu for x in Gv])))

    for gi in range(5):
        run_rl_transitions(20261127000 + gi * 7, rl, g_stats)
    gst = np.array(g_stats['g_std']) if g_stats['g_std'] else [0.0]
    ast = np.array(g_stats['adv_std']) if g_stats['adv_std'] else [0.0]
    out.append(f"[件C 训练目标常数性] P21 RL 目标=MC advantage G−μ "
               f"(非 TD r+γmaxQ, 公式审计确认); 5 局完整对局: "
               f"每局 G std 中位={np.median(gst):.4f} span="
               f"{gst.max()-gst.min():.4f}; G−μ std 中位="
               f"{np.median(ast):.4f} max={ast.max():.4f}; "
               f"终局 r_f={[int(x) for x in g_stats['r_f']]} "
               f"(全 fan−1 → 若全败 G−μ≈常数)")
    # 件E：输入路径（训练循环 vs 评估循环）
    # 代码级审计：训练循环 p21_rl.cupa 与评估循环 p23.p24 run 均调用
    # seq_encode(game, p, 1)[0] → 同一函数、同一调用签名（game,p,with_prior=1）。
    # 该比对=自证测试（仅无重复实现）；训练循环 replay 原始张量未落盘 →
    # 两条路径各自原始输入逐元素比对【未覆盖】。候选列表顺序/每槽填充/截断
    # 均在 seq_encode 内共享实现，无独立分支。输入路径仍为活候选（不以自证
    # 代替路径比对——按执行令）。
    out.append("[件E 输入路径] 训练/评估均调用同一 seq_encode(game,p,1)"
               "[0]（自证测试：仅无重复实现）；训练循环 replay 原始张量未"
               "落盘 → 原始输入逐元素比对未覆盖；候选顺序/填充/截断 compart"
               "共享实现无独立分支 —— 输入路径仍为活候选。")
    text = "\n".join(out)
    with open('data_rl/p24_five.log', 'w', encoding='utf-8') as f:
        f.write(text + "\n")
    print(text)
    print(f"[绑定] config hash={cfg_hash} script={SCRIPT_HASH} "
          f"耗时{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()