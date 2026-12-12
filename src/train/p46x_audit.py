# -*- coding: utf-8 -*-
"""P46 复核（只读）：件C 的扫描为何漏掉已证的 hp 盲区 + 目标位是否有可测空间
(1) 件C 用「setup + 随机手牌 + 随机 hp」的合成网格；setup 后 rnd=0、alive=3、
    敌手牌恒为 8 → 这三个特征跨箱方差恒为 0，扫描对它们天然无功率。
(2) 真实轨迹上直接测 P(BC 选 tao | 满血) vs P(BC 选 tao | 受伤) —— 这是 hp 盲区的
    锐利检验，聚合 TV 会把手牌/牌型的主效应稀释掉。
(3) 目标位空间：prior 的 bits 恒为「前两个合法目标」，而 _lt 按座位序返回 →
    先攻谁完全由座位决定。统计「按血量/手牌选目标」与座位序分歧的比例。
"""
import sys, os, random
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import torch
from collections import Counter
from full_dqn import act_choices, _lt
from p21_common import seq_encode
from p17b_fix_train import prior_decide
from p40a_respond import make_bc451
from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI

OUT = []


def log(s):
    print(s, flush=True)
    OUT.append(s)


def real_games(seedbase, bc, ngames=80):
    """BC451 真实轨迹：统计 hp 条件下的选 tao 率 + 目标位分歧。"""
    n_full = n_hurt = 0
    tao_full = tao_hurt = 0
    sha_dec = 0
    tgt_diff_hp = 0; tgt_diff_hand = 0; tgt_diff_any = 0
    n_targets_hist = Counter()
    for gi in range(ngames):
        sd = seedbase * 1000 + gi
        rr = random.Random(sd)
        base = RuleAI(rng=rr)
        g = DoudizhuGame(rng=rr, strat=base, mode='normal')
        g.recorder = None
        og = base.use_phase_action
        def u_phase(game, p):
            nonlocal n_full, n_hurt, tao_full, tao_hurt, sha_dec
            nonlocal tgt_diff_hp, tgt_diff_hand, tgt_diff_any
            if p.identity != 'zhu' or len(getattr(p, 'hand', []) or []) == 0:
                return og(game, p)
            cards = act_choices(p)
            if not cards:
                return og(game, p)
            n = len(cards)
            s = seq_encode(game, p, 1)[0]
            x = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                q = bc(x, head='policy')[0]
            m0 = torch.full((12,), -1e9)
            for k in range(n):
                m0[k] = 0.0
            m0[11] = 0.0
            a = int(torch.argmax(q[:12] + m0).item())
            nm = cards[a].name if a < n else 'skip'
            if p.hp >= p.maxHp:
                n_full += 1
                if nm == 'tao':
                    tao_full += 1
            else:
                n_hurt += 1
                if nm == 'tao':
                    tao_hurt += 1
            # 目标位空间：在 sha 决策点，比较座位序目标 vs 血量/手牌序目标
            if nm == 'sha':
                tgs = _lt(game, p, cards[a])
                n_targets_hist[len(tgs)] += 1
                if len(tgs) >= 2:
                    sha_dec += 1
                    by_hp = min(tgs, key=lambda t: (t.hp, t.seat))
                    by_hand = min(tgs, key=lambda t: (len(t.hand or []), t.seat))
                    if by_hp is not tgs[0]:
                        tgt_diff_hp += 1
                    if by_hand is not tgs[0]:
                        tgt_diff_hand += 1
                    if by_hp is not tgs[0] or by_hand is not tgs[0]:
                        tgt_diff_any += 1
            if a < n:
                pick = cards[a]
                tgs = _lt(game, p, pick)
                bits = tuple(1 if float(q[12 + 3 * a + j]) > 0.0 else 0.0
                             for j in range(3))
                sel = []
                if bits[0] and len(tgs) >= 1:
                    sel.append(tgs[0])
                if bits[1] and len(tgs) >= 2:
                    sel.append(tgs[1])
                if bits[2]:
                    sel.append(p)
                try:
                    game.use_card(p, pick, sel, as_card=pick)
                except Exception:
                    return og(game, p)
                return True
            return False
        base.use_phase_action = u_phase
        g.strat = base
        g.run_full_game(max_rounds=100)
    log(f"[真实轨迹 {ngames} 局] 满血决策 {n_full} / 受伤决策 {n_hurt}")
    log(f"  P(BC 选 tao | 满血) = {100.0*tao_full/max(1,n_full):.2f}% "
        f"({tao_full}/{n_full})")
    log(f"  P(BC 选 tao | 受伤) = {100.0*tao_hurt/max(1,n_hurt):.2f}% "
        f"({tao_hurt}/{n_hurt})")
    r = (tao_full/max(1,n_full)) / max(1e-9, tao_hurt/max(1,n_hurt))
    log(f"  满血/受伤 选桃率之比 = {r:.2f}×")
    log(f"[目标位] sha 决策点 {sha_dec}（≥2 合法目标）；合法目标数分布 "
        f"{dict(n_targets_hist)}")
    log(f"  「血量最低」与座位序分歧 {tgt_diff_hp}/{sha_dec} = "
        f"{100.0*tgt_diff_hp/max(1,sha_dec):.1f}%")
    log(f"  「手牌最少」与座位序分歧 {tgt_diff_hand}/{sha_dec} = "
        f"{100.0*tgt_diff_hand/max(1,sha_dec):.1f}%")
    log(f"  任一规则与座位序分歧 {tgt_diff_any}/{sha_dec} = "
        f"{100.0*tgt_diff_any/max(1,sha_dec):.1f}%")


def main():
    bc = make_bc451(20261127)
    real_games(20261127, bc, 80)
    with open('data_rl/p46x_audit.log', 'w', encoding='utf-8') as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == '__main__':
    main()
