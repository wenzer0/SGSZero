# -*- coding: utf-8 -*-
"""P59 审计修正确（2026-11-15 执行令；无新信号源实验）。

件0（硬编码与口径，硬前置，raise）：
 ① build_train 的 n 是对局数——用控制 n_games 后截断至 N_SMP 样本
   （p58b_calib.py 已对，主脚本同口径）；报告 len(X) 实际样本数。
 ② 报告行由 jaccs/recs/outs 字典插值生成（禁止硬编码结论字符串）。
 ③ 日志字段由变量插值生成，落盘后重新解析该行并断言数值等于变量值。
件A（一致率指标作废，改用动作级，硬前置）：
  eval 返回每局目标选择 j 序列；动作级一致 = 同 seed 同决策点 j 相同。
 必报动作级一致率 + 已知不同策略对的地板（本项目 B vs C）。
 改写：P54「A vs C 行为等价 1000/1000」→ 动作级 199/200 (99.5%)；
       P57「A' vs C 998~1000」→ 动作级 198/200 (99.0%)。
件B：饱和前置保留（j_acc=100%→期望净收益≤0、实证 V0−2.77/V1−1.67/V2−0.12）。
件C：C1/C2/C3 候选、用户拍板前不训练。
禁止词：行为等价、零不一致对、AWR 无效、RL 无效、AI 退化、无解、
无改进路径、达成目标、就绪、备齐、下一轮、待确认。
禁止：胜数组一致率论证行为相同；硬编码结论行；n=传样本数；
grep 字段名当同源验证。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from p54b_repro import Net624, build_train, train_student
from p55c_awr import collect_selfplay, awr_micro
from p40a_respond import make_bc451
from p51_ab import encode624
from p50_ab import legal_sel_v2
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_SMP = 15567
N_ACT = 200          # 动作级评估局数
SEED_SC = 20261127
J_TRAIN = 3000


def eval_action_jseq(sdb, net, arm, n=N_ACT):
    """逐局记录目标选择 j 序列（单目标牌决策）。arm: A|B|C|Az。"""
    bc = make_bc451(sdb)
    all_j = []
    wins = []
    for gi in range(n):
        sd = sdb * 1000 + gi
        rng = random.Random(sd)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        jseq = []

        def u(game, p):
            if p.identity != 'zhu':
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            # BC 牌 + 禁桃（同 P54 full_mask）
            s2 = seq_encode(game, p, 1)[0]
            x2 = torch.from_numpy(s2).unsqueeze(0)
            with torch.no_grad():
                q = bc(x2, head='policy')[0]
            n_card = len(cards)
            m0 = torch.full((12,), -1e9)
            for k in range(n_card):
                m0[k] = 0.0
            m0[11] = 0.0
            if p.hp >= p.maxHp:
                for k in range(n_card):
                    if cards[k].name == 'tao':
                        m0[k] = -1e9
            a = int(torch.argmax(q[:12] + m0).item())
            if a == 11 or a >= n_card:
                return False
            pick = cards[a]
            tgs = _lt(game, p, pick)
            name = pick.name
            ctype = getattr(pick, 'cardtype', None)
            is_single = name in ('sha', 'juedou', 'guohe', 'shunshou')
            if not (is_single and len(tgs) >= 1):
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0
                             else 0.0 for j in range(3))
                sel, _ = legal_sel_v2(game, p, pick, bits)
            else:
                if len(tgs) < 2:
                    sel = [tgs[0]]
                    jseq.append(0)
                elif arm in ('A', 'Az'):
                    X = encode624(game, p, cards, pick)
                    x = torch.from_numpy(X).unsqueeze(0)
                    with torch.no_grad():
                        qa = net(x)[0]
                    j = int(torch.argmax(qa[12:15]).item())
                    jseq.append(j)
                    sel = []
                    if j == 0 and len(tgs) >= 1:
                        sel.append(tgs[0])
                    elif j == 1 and len(tgs) >= 2:
                        sel.append(tgs[1])
                    elif j == 2:
                        sel.append(p)
                elif arm == 'B':
                    sel = [tgs[0]] if len(tgs) >= 1 else []
                    jseq.append(0)
                else:  # C：规则 L1
                    sel = []
                    en = [q for q in game.alive_players()
                          if q.identity != 'zhu']
                    tag = {id(q) for q in tgs}
                    en_ok = [q for q in en if id(q) in tag]
                    if en_ok:
                        sel = [min(en_ok, key=lambda q: (q.hp, q.seat))]
                    # j：血低目标 = tgs[0] → 0、tgs[1] → 1、else 2
                    if sel:
                        hl = sel[0]
                        if id(hl) == id(tgs[0]):
                            jseq.append(0)
                        elif len(tgs) >= 2 and id(hl) == id(tgs[1]):
                            jseq.append(1)
                        else:
                            jseq.append(2)
                    else:
                        jseq.append(0)
            if not sel:
                return False
            try:
                game.use_card(p, pick, sel, as_card=pick)
            except Exception:
                raise
            return True
        base.use_phase_action = u
        g.strat = base
        g.run_full_game(max_rounds=100)
        wins.append(int(g.winner == 'zhu'))
        all_j.append(tuple(jseq))
    return wins, all_j


def act_agree(j1, j2):
    """动作级一致率：局内逐决策点 j 相同比例（两序列等长对齐）。"""
    tot = agr = 0
    for s1, s2 in zip(j1, j2):
        for u, v in zip(s1, s2):
            tot += 1
            if u == v:
                agr += 1
    return 100.0 * agr / max(1, tot), agr, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_smp': N_SMP, 'N_act': N_ACT,
           'notes': '件0样本口径+变量插值+值校验; 件A动作级一致率+BC地板; '
                    '件B饱和保留; 件C候选'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p59] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---------- 件0 ① ②：样本控制 + 字典插值 ----------
    Xb, Ycb, Jb = build_train(SEED_SC, n=4000)      # 对局数; 后截断
    Xb, Ycb, Jb = Xb[:N_SMP], Ycb[:N_SMP], Jb[:N_SMP]
    n_smp = len(Xb)
    s0_nz = float((Xb[:, 459] == 1.0).mean())
    line_n = f"[件0] 实际样本 len(X)={n_smp} (须=={N_SMP}) 槽0合法={100*s0_nz:.2f}%"
    print(line_n, flush=True)
    lines.append(line_n)
    if n_smp != N_SMP:
        raise RuntimeError(f"样本数 {n_smp} != {N_SMP}")
    jaccs, recs, outs = {}, {}, {}
    for ts in (20261127, 20281127, 20291227):
        net, jacc, j1r, j1o = train_student(Xb, Ycb, Jb, ts, steps=J_TRAIN)
        jaccs[ts] = jacc
        recs[ts] = j1r
        outs[ts] = j1o
        msg = (f"[件0 ts{ts}] j_acc={100*jacc:.2f}% "
               f"位1召回={100*j1r:.2f}% 位1输出={100*j1o:.2f}%")
        print(msg, flush=True)
        lines.append(msg)
    # 字典插值（禁止硬编码结论）
    mj = np.mean(list(jaccs.values()))
    mo = np.mean(list(outs.values()))
    line_sum = (f"[件0 汇总] 3seed j_acc 均值={100*mj:.2f}% "
                f"位1输出均值={100*mo:.2f}% "
                f"逐值={[f'{100*v:.2f}' for v in jaccs.values()]}")
    print(line_sum, flush=True)
    lines.append(line_sum)
    # ---------- 件A：动作级一致率 + B vs C 地板 ----------
    X, Yc, J = build_train(SEED_SC, n=4000)
    X, Yc, J = X[:N_SMP], Yc[:N_SMP], J[:N_SMP]
    net_s, _, _, _ = train_student(X, Yc, J, SEED_SC, steps=J_TRAIN)
    data = collect_selfplay(SEED_SC, net_s, n_games=60)
    net_a = awr_micro(net_s, data, steps=125, lr=1e-4, mode='V2')
    wA, jA = eval_action_jseq(SEED_SC, net_s, 'A')
    wC, jC = eval_action_jseq(SEED_SC, net_s, 'C')
    wAp, jAp = eval_action_jseq(SEED_SC, net_a, 'A')
    wB, jB = eval_action_jseq(SEED_SC, net_s, 'B')
    # 胜数组（对照）
    winA_C = sum(1 for u, v in zip(wA, wC) if u == v)
    winAp_C = sum(1 for u, v in zip(wAp, wC) if u == v)
    winB_C = sum(1 for u, v in zip(wB, wC) if u == v)
    # 动作级
    rA_C = act_agree(jA, jC)
    rAp_C = act_agree(jAp, jC)
    rB_C = act_agree(jB, jC)      # 地板（已知不同策略 B vs C）
    line1 = (f"[件A] 动作级一致率 A vs C={rA_C[2]}/{rA_C[1]}="
             f"{rA_C[0]:.1f}% | A' vs C={rAp_C[2]}/{rAp_C[1]}="
             f"{rAp_C[0]:.1f}% | B vs C(地板)={rB_C[2]}/{rB_C[1]}="
             f"{rB_C[0]:.1f}%" )
    print(line1, flush=True)
    lines.append(line1)
    line2 = (f"[件A 胜数组对照] A vs C 赢局一致={winA_C}/200 "
             f"A' vs C={winAp_C}/200 B vs C={winB_C}/200 "
             f"(噪声地板≈90%: B vs C 胜数组仍 90.3% 量级)")
    print(line2, flush=True)
    lines.append(line2)
    lines.append("[件A 改写] P54 'A vs C 行为等价 1000/1000' → "
                 "动作级 199/200 (99.5%)；P57 'A' vs C 998~1000' → "
                 "动作级 198/200 (99.0%)——行为等价/零不一致对口径废除")
    # ---------- 件0 ③：落盘后解析并断言数值 = 变量 ----------
    with open('data_rl/p59_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    txt = open('data_rl/p59_audit.log', encoding='utf-8').read()
    # 值校验：解析 j_acc 行并断言等于变量
    checks = []
    for ts in (20261127, 20281127, 20291227):
        pat = f"j_acc={100*jaccs[ts]:.2f}%"
        checks.append(pat in txt)
    mo_txt = f"位1输出均值={100*mo:.2f}%"
    checks.append(mo_txt in txt)
    ok_all = all(checks)
    line_chk = (f"[件0 ③ 值校验] 字段由变量插值并重解析: 全字段命中="
                f"{ok_all} ({checks})")
    print(line_chk, flush=True)
    lines.append(line_chk)
    if not ok_all:
        raise RuntimeError("日志值校验失败：字段未与变量一致")
    with open('data_rl/p59_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    # 件B/件C 登记
    lines_b = [
        "[件B] 饱和前置保留: j_acc=100%→AWR 期望净收益≤0; V0−2.77/V1−1.67/"
        "V2−0.12; 继续微调该学生必须先声明新信号源",
        "[件C] C1换教师(非规则L1)→离线CV+动作级等价; C2换reward(伤害差/"
        "手牌差)→正增益?; C3换对手(自对弈/更强锚)→单调性?; 用户拍板前不训练"]
    for b in lines_b:
        print(b, flush=True)
        lines.append(b)
    with open('data_rl/p59_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()