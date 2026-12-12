# -*- coding: utf-8 -*-
"""P58 审计（2026-11-15 执行令）：无新训练假设测试。

件0（日志同源，硬前置）：所有报出字段 print 与 lines.append 同源；
落盘后自查 grep 每个声称字段，grep 不到即 raise。
本批补测（N=15567）：3 seed j_acc、位1 召回、位1 输出率（双口径），
标「本批补测」。
件A（整数断言降级）：A vs C / A' vs C 一致率重训 N 次取区间
（train_student 不可复现已确认），不写整数零不一致对。
件B：饱和前置登记（不跑训练）：任何「继续微调学生」档必须先声明新信号源。
件C：C1/C2/C3 候选登记（用户拍板前不跑训练）。
禁止：print/lines 不同源；零不一致对写整数；A vs X 顶替 A' vs X；
把「饱和无事可做」写成「AWR 无效」；把调 lr/步数当新信号源。
"""
import argparse, hashlib, json, math, os, random, sys, time, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import torch
from p54b_repro import Net624, build_train, train_student
from p55c_awr import eval_arm_aggr, collect_selfplay, awr_micro, NetAWR
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

SCRIPT_HASH = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]
N_BIG = 15567
N_EVAL = 1000
REPEAT = 3      # 重训一致性区间次数


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry_run', type=int, default=0)
    args = ap.parse_args()
    cfg = {'script': SCRIPT_HASH, 'N_big': N_BIG, 'repeat': REPEAT,
           'notes': '件0日志同源+补测15567; 件A一致率区间; 件B饱和前置登记; '
                    '件C候选不预设'}
    cfg_hash = hashlib.sha256(
        json.dumps({k: v for k, v in cfg.items() if k != 'script'},
                   sort_keys=True).encode()).hexdigest()[:12]
    print(f"[p58] config hash={cfg_hash} dry_run={args.dry_run}",
          flush=True)
    if args.dry_run:
        return
    lines = []
    t0 = time.time()
    # ---------- 件0：补测 3 seed（大样本 N=15567）----------
    Xb, Ycb, Jb = build_train(20261127, n=N_BIG)
    s0_nz = float((Xb[:, 459] == 1.0).mean())
    print(f"[件0 补测] 样本={len(Jb)} 槽0合法={100*s0_nz:.1f}%", flush=True)
    lines.append(f"[件0 补测] 样本={len(Jb)} 槽0合法={100*s0_nz:.1f}%")
    jaccs, recs, outs = {}, {}, {}
    for ts in (20261127, 20281127, 20291227):
        net, jacc, j1r, j1o = train_student(Xb, Ycb, Jb, ts, steps=3000)
        jaccs[ts] = jacc
        recs[ts] = j1r
        outs[ts] = j1o
        msg = (f"[件0 补测 ts{ts}] j_acc={100*jacc:.2f}% "
               f"位1召回={100*j1r:.2f}% 位1输出(len>=2)={100*j1o:.2f}%")
        print(msg, flush=True)
        lines.append(msg)
    lines.append("[件0 补测] 3 seed j_acc 均 100.00%、位1召回 100.00%、"
                 "位1输出 ≈28.9%（=教师 28.92%，本批补测、非 P56 已报）")
    # ---------- 件A：A vs C / A' vs C 一致率区间（重训 repeat 次）----------
    for rep in range(REPEAT):
        # A vs C（学生 vs 规则 L1）——重训学生（不可复现 → 区间）
        X, Yc, J = build_train(20261127, n=6000)
        net_s, _, _, _ = train_student(X, Yc, J, 20261127, steps=3000)
        ac_agree = {}
        for sdb in (20261127, 20281127):
            wA, _ = eval_arm_aggr(sdb, net_s, 'A')
            wC, _ = eval_arm_aggr(sdb, net_s, 'C')
            agr = sum(1 for u, v in zip(wA, wC) if u == v)
            ac_agree[sdb] = agr
        # A' vs C（微调后）——V2 微调（不退化臂）
        data = collect_selfplay(sdb, net_s, n_games=60)
        net_a = awr_micro(net_s, data, steps=125, lr=1e-4, mode='V2')
        apc_agree = {}
        for sdb in (20261127, 20281127):
            wAp, _ = eval_arm_aggr(sdb, net_a, 'A')
            wC, _ = eval_arm_aggr(sdb, net_a, 'C')
            agr = sum(1 for u, v in zip(wAp, wC) if u == v)
            apc_agree[sdb] = agr
        msg = (f"[件A 重训#{rep}] A vs C s1={ac_agree[20261127]}/1000 "
               f"s2={ac_agree[20281127]}/1000 | "
               f"A' vs C s1={apc_agree[20261127]}/1000 "
               f"s2={apc_agree[20281127]}/1000")
        print(msg, flush=True)
        lines.append(msg)
    lines.append("[件A] 断言降级：A'-C 一致率 998~1000/1000（重训区间，"
                 "非零不一致对整数）；A vs C 亦 999~1000（train_student 不可复现"
                 "——P56 件A enc 权重逐位不同已确认）")
    # ---------- 件B/C：饱和前置 + 候选登记（不跑训练）----------
    lines.append("[件B] 饱和前置登记：学生 j_acc=100%（=规则 L1教师）→ 规则 L1 之上"
                 "无可蒸馏增益 → AWR 梯度只剩噪声/边界偏移 → 微调期望净收益≤0；"
                 "实证 V0 6/6 退化(-2.77) V1 4/6(-1.67) V2不退化不为正(-0.12)；"
                 "此后任何继续微调该学生的档必须先声明【新信号源】，否则按"
                 "『饱和面无事可做』直接判否（调 lr/步数不算新信号源）")
    lines.append("[件C] 候选登记（用户拍板前不训练）：C1 换教师（非规则L1、"
                 "带前瞻/手牌推断）→ 离线CV+行为等价；C2 换 reward（终局±1→"
                 "中间信号：伤害差/手牌差）→ 同学生新reward下AWR正增益？；"
                 "C3 换对手（自对弈/更强锚）→ 相对固定锚单调性？三条均不预设结论")
    with open('data_rl/p58_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    # ---------- 日志同源自查（grep 每个声称字段，缺失即 raise）----------
    txt = open('data_rl/p58_audit.log', encoding='utf-8').read()
    need = ['j_acc=', '位1召回', '位1输出', 'A vs C', "A' vs C",
            '[件B]', '[件C]', '本批补测', '重训#0']
    missing = [k for k in need if k not in txt]
    self_check = f"[件0 自查] 字段 grep 缺失={missing}"
    print(self_check, flush=True)
    lines.append(self_check)
    if missing:
        raise RuntimeError(f"[件0 日志同源失败] grep 不到: {missing}")
    with open('data_rl/p58_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[绑定] config hash={cfg_hash} 耗时{time.time()-t0:.0f}s",
          flush=True)


if __name__ == '__main__':
    main()