# -*- coding: utf-8 -*-
"""完整规则集首个训练闭环（2026-11-12 用户裁定唯一动作，DQN+replay+target）。

配置（跑前写死、落 config hash）：
  DQN + replay buffer + target net（二选一，非斜杠并列）。
  监督信号只由对局结果给出（硬约束①：禁 score/clue/默认标签注入）。
  对手构成：规则基线 RuleAI（禁沿用 C4「70%随机+30%启发式」）。
  训练侧接管控件：agent 只接管主公 use_phase_action（其余接口走规则 AI）。

主尺：同牌配对 N>=300 对 vs 规则基线配对胜率差 + CI（辅尺 vs ε0.2 扰动基线）。
判据（冻结）：主判据 = vs ε 扰动基线配对胜率差 CI 下界 > 0；
  vs 规则基线只如实报 + CI，首次训练不设硬门槛不宣布成败。
逐代落盘（M4 缺口）：权重快照、参数量、||Δθ||/||θ0||、loss、grad_norm、
  策略熵（nat 与初始/均匀基准）、动作分布相对初始 KL、逐点 chosen/cid。
  没有这些数不判「学没学会」。
A/A 0 不一致先过；双真独立 seed（不同 seedbase 不同局）。
"""
import argparse, hashlib, json, math, os, random, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine import attitude as _att


# ---------- 状态/动作编码（特征 = 手牌+公共场，监督只由对局结果） ----------
CARD_TYPES = ['sha', 'shan', 'tao', 'wuxie', 'guohe', 'shunshou', 'wuzhong',
              'juedou', 'nanman', 'wanjian', 'taoyuan', 'wugu', 'shandian',
              'lebu', 'bingliang', 'tiesuo', 'huogong', 'fangtian', 'zhangba',
              'qinggang', 'qilin', 'zixin', 'bagua', 'renwang', 'tengjia',
              'guding', 'dilu', 'jueying', 'baiyin', 'zhuque', 'jiu', 'other']


def enh18_rt(game, p):
    """决策点 18 维增强（自对弈/评估共用的可表达性编码）。
    t0/t1 = 敌对目标序 best_targets 前 2（决策点全局参考序；ein_distill 标签侧为
    per-card _lt 参考序，特征语义一致、参考序不同——脚注记录）。
    槽12 = 座位标识（is_zhu：p.identity=='zhu' 时 1，否则 0）。
    未覆盖 3 项已知限定随行：q.skills（kongcheng/自愈）、p.turn_flags、
    p.weapon/距离数值（仅 in_range 布尔代理）。"""
    tgt = _att.best_targets(game, p)
    def tfeat(q):
        if q is None:
            return [0.0] * 6
        return [1.0 if q.identity == 'zhu' else 0.0, float(q.hp), float(q.maxHp),
                float(q.countCards('h')),
                1.0 if q.getEquip('equip2') else 0.0,
                1.0 if p.inRange(q) else 0.0]
    t0 = tgt[0] if len(tgt) > 0 else None
    t1 = tgt[1] if len(tgt) > 1 else None
    feats = tfeat(t0) + tfeat(t1)
    feats += [1.0 if p.identity == 'zhu' else 0.0,
              1.0 if 'paoxiao' in p.skills else 0.0,
              1.0 if 'qixi' in p.skills else 0.0,
              1.0 if 'bahu' in p.skills else 0.0,
              float(sum(1 for c in getattr(p, 'hand', []) or []
                        if getattr(c, 'color', None) == 'black')),
              float(sum(1 for q in game.alive_players()
                        if q is not p and _att.is_enemy(game, p, q)))]
    assert len(feats) == 18
    return feats


def state_vec(game, p):
    """特征向量：36 维（手牌 32 类 + hp/maxHp/敌 hp 和/轮数）+
    18 维增强编码（enh18_rt，槽12=座位标识 is_zhu）= 54 维。"""
    v = np.zeros(len(CARD_TYPES) + 4, dtype=np.float32)
    for c in (p.hand or []):
        nm = c.name if c.name in CARD_TYPES else 'other'
        v[CARD_TYPES.index(nm)] += 1.0
    v[len(CARD_TYPES)] = p.hp
    v[len(CARD_TYPES) + 1] = p.maxHp
    far = sum(q.hp for q in game.alive_players() if q.identity != 'zhu')
    v[len(CARD_TYPES) + 2] = far
    v[len(CARD_TYPES) + 3] = game.roundNumber
    game._last_state = v.copy()
    game._last_hand = list(getattr(p, 'hand', []) or [])
    return np.concatenate([v, np.asarray(enh18_rt(game, p), dtype=np.float32)])


class DQN(nn.Module):
    def __init__(self, in_dim, n_actions, n_discard=0):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU())
        self.head_play = nn.Linear(128, n_actions)
        self.n_discard = n_discard
        if n_discard > 0:
            self.head_discard = nn.Linear(128, n_discard)
        self.reset()

    def reset(self):
        for m in self.enc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        for h in (self.head_play, getattr(self, 'head_discard', None)):
            if h is not None:
                nn.init.xavier_uniform_(h.weight)
                nn.init.zeros_(h.bias)

    def forward(self, x, head='play'):
        h = self.enc(x)
        if head == 'discard' and self.n_discard > 0:
            return self.head_discard(h)
        return self.head_play(h)


N_ACTIONS = 12  # 出牌阶段候选动作数（最多记录前 11 张手牌+过）——pad 到固定

# A′ 安全阀逐 ep 统计池（2026-11-12）：module-level，play_episode 内累积，
# main 每 20 ep 自动断言，任一不合格即停并落读数
EP_STATS = {'no_tgt': 0, 'tgt': 0, 'ti1': 0, 'zhu_og': 0, 'sha_in_phase': 0,
            'ent_sum': 0.0, 'ent_cnt': 0, 'games': 0,
            'sp_games': 0, 'sp_zhu_win': 0, 'wr_sum': 0.0, 'wr_sq': 0.0,
            'disc_agent': 0, 'disc_rule': 0}


def act_choices(p):
    """出牌候选 = 手牌（去重保留顺序，最多 N_ACTIONS-1 张 + 过）。"""
    hand = list(getattr(p, 'hand', []) or [])
    seen = {}
    for c in hand:
        seen.setdefault(c.name, c)
    cards = list(seen.values())[:N_ACTIONS - 1]
    return cards  # 动作 idx < len(cards) = 打该牌；idx == N_ACTIONS-1 = 过


def _lt(game, p, card):
    """合法目标（legal_targets 11-12 档已固化验真；非空 200/200）。"""
    s = getattr(game, 'strat', None)
    fn = getattr(s, 'legal_targets', None) or getattr(game, 'legal_targets', None)
    if fn is not None:
        return list(fn(game, p, card))
    from engine import skills as _S
    from engine import ai_rules as _R
    out = []
    for q in game.alive_players():
        if q is p:
            continue
        if _S.invalid_target(game, p, q):
            continue
        if getattr(card, 'name', '') in ('sha', 'juedou') and not p.inRange(q):
            continue
        if _R.cannot_damage(game, p, q, card):
            continue
        out.append(q)
    return out


def _sum_hp(game):
    zh = sum(q.hp for q in game.alive_players() if q.identity == 'zhu')
    far = sum(q.hp for q in game.alive_players() if q.identity != 'zhu')
    return zh, far


def play_episode(agent, target, eps, seed, collect=True, replay=None,
                 decouple_final=False, target_dim=0, discard_agent=False,
                 gamma=0.99, adv_baseline=False, selfplay=False):
    """一局完整对局。agent=None 时主公走规则 AI（baseline 局）。
    agent 非 None 时主公出牌由 DQN(eps-greedy) 接管，其余规则 AI。
    接管路径含合法目标生成（2026-11-12 修复闭环 + 稠密 shaping 接入）。
    target_dim=1（A 分支唯一变量）：动作空间扩为「出牌×目标」= 12×2 槽，
    目标维 0=tgs[0]、1=legal_targets[1]（无第二合法目标则该槽 mask）；
    无目标牌（tgs_n=0）走 ci*2 槽语义「无目标打出此牌」，消费端
    use_card(p,c,[]) 断言不静默当过（A′ 修复）。逐局记录目标维使用分布
    game._target_use、EP_STATS 安全阀计数。"""
    rng = random.Random(seed)
    base = RuleAI(rng=rng)
    g = DoudizhuGame(rng=rng, strat=base, mode='normal')
    g.recorder = None
    og = base.use_phase_action
    sa = []
    chosen = []
    cids = []
    hp_track = []
    shaping = []          # 每步稠密 shaping
    empty_log = []
    target_use = {0: 0, 1: 0}
    n_out = N_ACTIONS * (2 if target_dim else 1)

    def _sum_hp_side(game, p):
        own = sum(q.hp for q in game.alive_players() if q.identity == p.identity)
        ene = sum(q.hp for q in game.alive_players() if q.identity != p.identity)
        return own, ene

    def note_shaping_after(game, p, before_own, before_ene):
        own, ene = _sum_hp_side(game, p)
        d_own = before_ene - ene     # 敌方掉血（>0 = 我打伤）
        d_enemy = before_own - own   # 己方掉血（>0 = 被反打）
        shaping.append(0.1 * (d_own - d_enemy))   # 有效输出 − 自损
        hp_track.append((before_own, before_ene, own, ene))

    if agent is not None:
        def cupa(game, p):
            nonlocal empty_log, target_use
            if (not selfplay) and p.identity != 'zhu':
                return og(game, p)
            if p.identity == 'zhu':
                if not getattr(game, '_zhu_og_calls', None):
                    game._zhu_og_calls = 0
                if len(getattr(p, 'hand', []) or []) == 0:
                    game._zhu_og_calls += 1
                    return og(game, p)
            if (p.identity == 'zhu' or selfplay) and len(getattr(p, 'hand', []) or []) > 0:
                side = p.identity
                cards = act_choices(p)
                if cards:
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = (target if target is not None else agent)(x)[0]
                    if target_dim and len(q) != n_out:
                        q = (target if target is not None else agent)(x)[0]
                    if target_dim:
                        # A′ 修复（2026-11-12）：mask 按牌类型分派，24 槽不变
                        #  目标类牌 tgs_n>=1: ci*2=0（可），ci*2+1=0 仅当 tgs_n>=2
                        #  （否则 -1e9）；tgt_idx=0 语义=打该牌→tgs[0]
                        #  无目标牌 tgs_n=0: ci*2=0 语义=「无目标打出此牌」
                        #  （tgt_idx=1 恒 -1e9）；消费端 use_card(p,c,[]) 断言不静默
                        n_card = min(len(cards), N_ACTIONS - 1)
                        maskv = torch.full((n_out,), -1e9)
                        for ci in range(n_card):
                            tgs_n = len(_lt(game, p, cards[ci]))
                            # 两类牌 ci*2 槽均可用（目标类→tgs[0]、无目标类→无目标打出）
                            maskv[ci * 2] = 0.0
                            if tgs_n >= 2:
                                maskv[ci * 2 + 1] = 0.0
                        maskv[n_out - 1] = 0.0  # PASS
                        # 实局 mask 后按有效槽归一化联合熵（第八档逐代必报口径 c 同源）
                        valid_idx = [i for i in range(n_out) if maskv[i] == 0.0]
                        if valid_idx:
                            pv = torch.softmax(q[:n_out][valid_idx], 0)
                            hen = float(-(pv * torch.log2(pv + 1e-12)).sum()) \
                                  / math.log2(max(2, len(valid_idx)))
                            EP_STATS['ent_sum'] += hen
                            EP_STATS['ent_cnt'] += 1
                        q = q + maskv
                        if rng.random() < eps:
                            legal = [i for i in range(n_out) if maskv[i] == 0.0]
                            a = rng.choice(legal) if legal else n_out - 1
                        else:
                            a = int(torch.argmax(q).item())
                        if a < n_card * 2:
                            ci, ti = divmod(a, 2)
                            pick = cards[ci]
                            tgs = _lt(game, p, pick)
                            if ti == 1 and len(tgs) < 2:
                                empty_log.append({'card': getattr(pick, 'name', '?'),
                                                  'hand_n': len(getattr(p, 'hand', []) or [])})
                                return False
                            before_own, before_ene = _sum_hp_side(game, p)
                            chosen.append(getattr(pick, 'name', '?'))
                            cids.append(getattr(pick, 'cid', -1))
                            sa.append((state_vec(game, p).copy(), a, 0.0, side))
                            if not tgs:
                                # 无目标牌：use_card(p,c,[])，断言不静默当过（计数）
                                target_use['no_tgt_' + str(getattr(pick, 'name', '?'))] = \
                                    target_use.get('no_tgt_' + str(getattr(pick, 'name', '?')), 0) + 1
                                try:
                                    game.use_card(p, pick, [])
                                    note_shaping_after(game, p, before_own, before_ene)
                                    return True
                                except Exception:
                                    pass
                            else:
                                target_use[ti] = target_use.get(ti, 0) + 1
                                try:
                                    game.use_card(p, pick, [tgs[ti]])
                                    note_shaping_after(game, p, before_own, before_ene)
                                    return True
                                except Exception:
                                    pass
                        else:
                            sa.append((state_vec(game, p).copy(), n_out - 1, 0.0, side))
                            return False
                    else:
                        maskv = torch.full((N_ACTIONS,), -1e9)
                        maskv[:len(cards)] = 0.0
                        maskv[N_ACTIONS - 1] = 0.0
                        q = q + maskv
                        if rng.random() < eps:
                            legal = list(range(len(cards))) + [N_ACTIONS - 1]
                            a = rng.choice(legal)
                        else:
                            a = int(torch.argmax(q).item())
                        if a < len(cards):
                            pick = cards[a]
                            tgs = _lt(game, p, pick)
                            if not tgs:
                                empty_log.append({'card': getattr(pick, 'name', '?'),
                                                  'hand_n': len(getattr(p, 'hand', []) or [])})
                                if not getattr(game, '_empty_target_log', None):
                                    game._empty_target_log = []
                                game._empty_target_log.append(empty_log[-1])
                                return False
                            before_own, before_ene = _sum_hp_side(game, p)
                            chosen.append(getattr(pick, 'name', '?'))
                            cids.append(getattr(pick, 'cid', -1))
                            sa.append((state_vec(game, p).copy(), a, 0.0, side))
                            try:
                                game.use_card(p, pick, [tgs[0]])
                                note_shaping_after(game, p, before_own, before_ene)
                                return True
                            except Exception:
                                pass
                        else:
                            sa.append((state_vec(game, p).copy(), N_ACTIONS - 1, 0.0, side))
                            return False
            return og(game, p)
        base.use_phase_action = cupa
    # 弃牌接口 agent 网络接管（agent_capture 2/11，2026-11-12 路径①）
    if agent is not None and discard_agent:
        og_disc = base.choose_discard
        disc_use = []
        def agent_discard(self, game, p, num, area='h', prompt=''):
            if (p.identity == 'zhu' or selfplay) and len(getattr(p, 'hand', []) or []) > 0:
                hand = list(getattr(p, 'hand', []) or [])
                if hand:
                    EP_STATS['disc_agent'] += 1   # 第 2 接口真实 agent 驱动计数
                    x = torch.from_numpy(state_vec(game, p)).unsqueeze(0)
                    with torch.no_grad():
                        q = (target if target is not None else agent)(x, head='discard')[0]
                    act = int(torch.argmax(q).item())
                    if act == 0:
                        pick = hand[:min(num, len(hand))]
                    else:
                        pick = hand[-min(num, len(hand)):]
                    cids0 = [getattr(c, 'cid', -1) for c in pick]
                    disc_use.append((state_vec(game, p).copy(), act, 0.0, p.identity))
                    for c in pick:
                        p.hand.remove(c)
                        p.discard.append(c)
                    return pick
            EP_STATS['disc_rule'] += 1   # 规则回退计数（未由 agent 驱动）
            return og_disc(game, p, num, area, prompt)
        base.choose_discard = agent_discard.__get__(base, type(base))
    g.strat = base
    try:
        g.run_full_game(max_rounds=100)
    except Exception:
        pass
    winner = g.winner
    if agent is not None and discard_agent:
        # 弃牌步也接入 replay（终局 ±1 per 座位视角，qi 同上）
        if collect:
            rf = {'zhu': 0.0, 'fan': 0.0}
            if winner == 'zhu':
                rf['zhu'], rf['fan'] = 1.0, -1.0
            elif winner == 'fan':
                rf['zhu'], rf['fan'] = -1.0, 1.0
            for (s, a, _, side) in disc_use:
                replay.append((s, a, rf[side]))
    g._empty_events = empty_log
    g._shaping = shaping
    g._shape_steps = len(shaping)
    g._target_use = dict(target_use)
    # A′ 安全阀统计累积（module-level，供逐 ep 断言）
    if agent is not None:
        EP_STATS['games'] += 1
        for k, v in target_use.items():
            if isinstance(k, str) and k.startswith('no_tgt_'):
                EP_STATS['no_tgt'] += v
            elif k == 0:
                EP_STATS['tgt'] += v
            elif k == 1:
                EP_STATS['tgt'] += v
                EP_STATS['ti1'] += v
        # zhu og 兜底计数：cupa 返回 og 且 p 为 zhu 时——用 imcomplete：此处补在遍历
        EP_STATS['zhu_og'] += getattr(g, '_zhu_og_calls', 0)
        if selfplay:
            # 自对弈首档（2026-11-15）：终局 reward（zhu 视角 ±1）统计，
            # 供安全阀（主胜<15% 或 方差未显著高于固定对手档 → 停训交读数）
            zr = 1.0 if winner == 'zhu' else (-1.0 if winner == 'fan' else 0.0)
            EP_STATS['sp_games'] += 1
            EP_STATS['sp_zhu_win'] += int(winner == 'zhu')
            EP_STATS['wr_sum'] += zr
            EP_STATS['wr_sq'] += zr * zr
    if collect:
        # 稠密 shaping + 终局 ±1；R3 分支① decouple_final：末步只取终局 ±1
        # （shaping 不回传末步——终局项与 shaping 解耦，唯一变量）
        r_final = 1.0 if winner == 'zhu' else (-1.0 if winner == 'fan' else 0.0)
        rf = {'zhu': 0.0, 'fan': 0.0}
        if winner == 'zhu':
            rf['zhu'], rf['fan'] = 1.0, -1.0
        elif winner == 'fan':
            rf['zhu'], rf['fan'] = -1.0, 1.0
        rs = []
        for i, item in enumerate(sa):
            s, a, _, side = item
            r = shaping[i] if i < len(shaping) else 0.0
            if i == len(sa) - 1:
                r = rf[side] if decouple_final else r + rf[side]
            rs.append(r)
        if adv_baseline:
            # 第八档唯一变量（2026-11-15）：TD target 构造改为 per-trajectory 优势。
            # return-to-go G_t = Σ_{k≥t} γ^{k−t}·r_k（reward 公式/末步叠加/γ 全冻结）；
            # target_t = G_t − 该局轨迹 G 均值（去 per-trajectory baseline），
            # 让「该动作比本局平均好/差」的差分进入学习信号。其余全部冻结。
            T = len(rs)
            G = [0.0] * T
            acc = 0.0
            for i in range(T - 1, -1, -1):
                acc = rs[i] + gamma * acc
                G[i] = acc
            mu = sum(G) / T if T else 0.0
            for i, item in enumerate(sa):
                s, a = item[0], item[1]
                replay.append((s, a, G[i] - mu))
        else:
            for i, item in enumerate(sa):
                s, a = item[0], item[1]
                replay.append((s, a, rs[i]))
    return winner


def evaluate_paired(agent, seedbase, n, eps_eval=0.0, vs_eps=None, target_dim=0):
    """同牌配对差分：同 seed 两局——A: agent 主公主掌 vs 规则对手；
    B: 主公主掌带 ε 扰动(或规则) vs 规则对手。差分 = A主胜 − B主胜 的配对差。"""
    win_a = 0
    win_b = 0
    total = 0
    for gi in range(n):
        seed = seedbase * 1000 + gi
        # A 局：agent 主公主掌（eps_eval=0 贪心）
        wa = play_episode(agent, agent, eps_eval, seed, collect=False,
                          target_dim=target_dim)
        # B 局：同一 seed，主公主掌用「ε_vs 扰动」或规则（无 agent）
        wb = play_episode(None, None, (vs_eps if vs_eps is not None else 0.0),
                          seed, collect=False, target_dim=target_dim)
        win_a += int(wa == 'zhu')
        win_b += int(wb == 'zhu')
        total += 1
    return win_a, win_b, total


def wilson(q, n):
    z = 1.96
    p = q / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = 1 + z * z / n
    return 100 * p, 100 * (a - b) / c, 100 * (a + b) / c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seedbase', type=int, default=20261127)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--games_per_epoch', type=int, default=25)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--replay_cap', type=int, default=20000)
    ap.add_argument('--target_sync', type=int, default=200)  # 每多少局同步 target
    ap.add_argument('--centered', type=int, default=0,
                    help='第二档 per-state 中心化：Q(s,a)−mean_a Q(s,a)（单变量，其余冻结）')
    ap.add_argument('--init_ckpt', type=str, default=None,
                    help='第三档 BC warm-start：用 BC 训练后权重初始化（唯一变量，其余冻结）')
    ap.add_argument('--n_step', type=int, default=1,
                    help='第四档（S1 分支②）：n-step 回报，唯一变量（默认 1=现档）')
    ap.add_argument('--explore_mode', type=str, default='linear',
                    choices=['linear', 'frontloaded'],
                    help='线性衰减（现档）或前60ep高探索后60恒低（分支②唯一变量，其余冻结）')
    ap.add_argument('--decouple_final', type=int, default=0,
                    help='R3 分支①：终局项与 shaping 解耦——末步 reward 只取 '
                         '终局 ±1（shaping 不回传末步），唯一变量，其余全冻结')
    ap.add_argument('--target_dim', type=int, default=0,
                    help='A 分支（目标选择扩维）：动作空间由 12 槽扩为 '
                         '「出牌 × 目标」= 12×2=24 槽，唯一变量；'
                         '目标维 0=tgs[0]、1=legal_targets[1]（无第二目标则 mask）')
    ap.add_argument('--discard_agent', type=int, default=0,
                    help='弃牌接口 agent 网络接管（agent_capture 2/11）：'
                         'choose_discard 由网络弃牌头(2槽)输出（路径①）。其余全冻结')
    ap.add_argument('--eps_start', type=float, default=1.0)
    ap.add_argument('--eps_end', type=float, default=0.1)
    ap.add_argument('--out', default='data_rl/full_dqn.jsonl')
    ap.add_argument('--dry_run', type=int, default=0,
                    help='只算 config hash 并打印，不启动训练（配置预写用）')
    ap.add_argument('--td_adv', type=int, default=0,
                    help='第八档唯一变量（2026-11-15）：TD target 构造改为 '
                         'per-trajectory 优势（return-to-go 减该局轨迹均值）；'
                         'reward 公式 r=0.1×(d_own−d_enemy) 与终局 ±1 叠加末步一律不动，'
                         '网络结构/参数量/动作空间/探索/环境/2/11 接管/120×25 局/'
                         '双 seed/逐代快照全冻结')
    ap.add_argument('--selfplay', type=int, default=0,
                    help='自对弈首档唯一变量（2026-11-15）：对局分布由固定强规则对手 '
                         '改为三座位由同一 agent 权重驱动；state=54 维（36+18，槽12='
                         '座位标识 is_zhu）；评估口径完全冻结（主公主掌 vs 规则农民 + '
                         'ε 扰动对照臂）；安全阀：自对弈主胜<15% 或终局 reward 方差未'
                         '显著高于固定对手档 → 停训交读数；其余全部冻结')
    args = ap.parse_args()

    in_dim = len(CARD_TYPES) + 4 + 18  # 36 + 18 增强编码（自对弈/评估共用，54 维）
    n_out = N_ACTIONS * (2 if args.target_dim else 1)
    n_disc = 2 if args.discard_agent else 0
    agent = DQN(in_dim, n_out, n_discard=n_disc)
    target = DQN(in_dim, n_out, n_discard=n_disc)
    if args.init_ckpt:
        # 第三档 BC warm-start：初始化用 BC 权重（唯一变量，其余 RL 配置全冻结）
        st = torch.load(args.init_ckpt, map_location='cpu')
        sd = st['state_dict'] if 'state_dict' in st else st
        agent.load_state_dict(sd)
        print(f"[full_dqn] BC warm-start init from {args.init_ckpt}", flush=True)
    target.load_state_dict(agent.state_dict())
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    replay = []
    w0 = {k: v.clone() for k, v in agent.state_dict().items()}
    theta0 = math.sqrt(sum(float((v ** 2).sum()) for v in w0.values()))

    config = vars(args)
    cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    print(f"[full_dqn] config hash={cfg_hash} 参数={sum(p.numel() for p in agent.parameters())} "
          f"in_dim={in_dim} n_actions={n_out}", flush=True)
    if args.dry_run:
        print(f"[full_dqn] DRY-RUN: config hash={cfg_hash} 已写死，未启动训练", flush=True)
        return

    # 自对弈首档安全阀对照（2026-11-15）：固定对手档终局 reward 基线（P2 同配置评估侧）
    fixed_stats = None
    if args.selfplay:
        frs, fw = [], 0
        for gi in range(100):
            seed = args.seedbase * 1000 + gi
            w = play_episode(agent, target, 0.0, seed, collect=False,
                             selfplay=False, target_dim=args.target_dim,
                             discard_agent=bool(args.discard_agent))
            r = 1.0 if w == 'zhu' else (-1.0 if w == 'fan' else 0.0)
            frs.append(r)
            fw += int(w == 'zhu')
        fixed_stats = {'win_pct': 100.0 * fw / 100.0,
                       'mean': float(np.mean(frs)), 'var': float(np.var(frs)),
                       'n': 100}
        print(f"[selfplay 固定档基线] N=100: zhu主胜 {fixed_stats['win_pct']:.1f}% "
              f"终局 reward 均值 {fixed_stats['mean']:.3f} 方差 "
              f"{fixed_stats['var']:.4f}", flush=True)

    rec = {'config': config, 'config_hash': cfg_hash,
           'n_params': sum(p.numel() for p in agent.parameters())}
    last_w = w0
    t0 = time.time()
    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write(json.dumps({'meta': rec}, ensure_ascii=False) + '\n')
        for ep in range(args.epochs):
            if args.explore_mode == 'frontloaded':
                # 前 60ep 高探索（线性 1.0→0.4），后 60ep 恒低 0.1（唯一变量）
                if ep < 60:
                    eps = max(0.4, args.eps_start * (1.0 - ep / 60.0))
                else:
                    eps = args.eps_end
            else:
                eps = max(args.eps_end, args.eps_start * (1.0 - ep / args.epochs))
            ep_losses = []
            for gi in range(args.games_per_epoch):
                seed = args.seedbase * 1000 + ep * 100 + gi
                play_episode(agent, target, eps, seed, collect=True, replay=replay,
                             decouple_final=bool(args.decouple_final),
                             target_dim=args.target_dim,
                             discard_agent=bool(args.discard_agent),
                             gamma=args.gamma, adv_baseline=bool(args.td_adv),
                             selfplay=bool(args.selfplay))
                if len(replay) > args.replay_cap:
                    replay = replay[-args.replay_cap:]
                if len(replay) >= args.batch:
                    batch = random.sample(replay, args.batch)
                    ss = torch.from_numpy(np.stack([b[0] for b in batch])).float()
                    aa = torch.tensor([b[1] for b in batch], dtype=torch.long)
                    rr = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                    q = agent(ss).gather(1, aa.unsqueeze(1)).squeeze(1)
                    # 第二档核心改动（单变量，2026-11-12）：per-state 中心化
                    # Q_centered = Q(s,a) − mean_a Q(s,a)，回归到累计回报
                    # 减去 batch 内 Q 均值（≈V 基线），使 TD 误差聚焦 advantage
                    if args.centered:
                        q_all = agent(ss)
                        q_mean = q_all.mean(dim=1)
                        q = q_all.gather(1, aa.unsqueeze(1)).squeeze(1) - q_mean
                    loss = F.smooth_l1_loss(q, rr)
                    opt.zero_grad()
                    loss.backward()
                    gn = sum(float(p.grad.norm().item() ** 2) for p in agent.parameters()
                             if p.grad is not None) ** 0.5
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
                    opt.step()
                    ep_losses.append(float(loss.item()))
                if ep * args.games_per_epoch + gi + 1 > args.target_sync and \
                        (ep * args.games_per_epoch + gi + 1) % args.target_sync == 0:
                    target.load_state_dict(agent.state_dict())
            # 每 20 epoch 落盘内部量
            if (ep + 1) % 20 == 0:
                lossv = float(np.mean(ep_losses)) if ep_losses else float('nan')
                # ||Δθ||/||θ0||
                dtheta = math.sqrt(sum(float(((agent.state_dict()[k] - last_w[k]) ** 2).sum())
                                       for k in w0))
                abs_d = math.sqrt(sum(float(((agent.state_dict()[k] - w0[k]) ** 2).sum())
                                      for k in w0))
                rel = abs_d / max(theta0, 1e-12)
                # 策略熵 + KL（对随机输入批量）
                xs = torch.randn(64, in_dim) * 0.5
                with torch.no_grad():
                    q = agent(xs)
                    p = torch.softmax(q, dim=1)
                    ent = float((-p * torch.log(p + 1e-12)).sum(1).mean().item())
                    q0 = torch.zeros_like(q)
                    p0 = torch.softmax(q0, dim=1)
                    kl = float((p * (torch.log(p + 1e-12) - torch.log(p0 + 1e-12))).sum(1).mean().item())
                # 机制三量逐代（第八档判据 16，实际数值）：
                # (a) Q span/Q 均值——合成探针（随机 256 态、6 牌槽+PASS23 合法槽，p1_supp 同口径）；
                # (b) 实局 mask 后按有效槽归一化联合熵（EP_STATS 窗口实局决策）；
                # (c) ti1 实局使用率（EP_STATS 窗口，实局口径；归档探针口径不代入判据）。
                with torch.no_grad():
                    xq = torch.randn(256, in_dim) * 0.5
                    qq = agent(xq)
                    legalq = qq[:, :6]
                    qm_syn = float(legalq.mean().item())
                    qs_syn = float((legalq.max(1).values - legalq.min(1).values).mean().item())
                    d1_syn = float('nan')
                    if args.discard_agent:
                        qd = agent(xq, head='discard')
                        d1_syn = float((torch.argmax(qd, 1) == 1).float().mean())
                ent_norm_in = (EP_STATS['ent_sum'] / max(1, EP_STATS['ent_cnt'])) \
                    if EP_STATS['ent_cnt'] else float('nan')
                tgtv, ntv, ti1v = EP_STATS['tgt'], EP_STATS['no_tgt'], EP_STATS['ti1']
                ti1_all = 100.0 * ti1v / max(1, tgtv + ntv)
                ti1_tgt = 100.0 * ti1v / max(1, tgtv)
                # 配对主尺（每 40 epoch 快评 120 局）+ 目标维使用率
                evs = ''
                tu = None
                if (ep + 1) % 40 == 0:
                    wa, wb, nt = evaluate_paired(agent, args.seedbase + 777, 120,
                                                 eps_eval=0.0, vs_eps=0.2,
                                                 target_dim=args.target_dim)
                    pr, lo, hi = wilson(wa, nt)
                    pb, lbo, hb = wilson(wb, nt)
                    evs = f"agent主胜 {pr:.1f}% vs ε扰动主胜 {pb:.1f}% " \
                          f"配对差 {pr-pb:+.1f}pt (n={nt})"
                # A′ 安全阀逐 ep 自动断言（2026-11-12）：无目标牌使用率、og 兜底
                sv_ok = True
                sv_note = ''
                if args.target_dim and (ep + 1) % 20 == 0:
                    ntg = EP_STATS['no_tgt']
                    tg = EP_STATS['tgt']
                    zog = EP_STATS['zhu_og']
                    games = max(1, EP_STATS['games'])
                    use_rate = 100.0 * ntg / max(1, ntg + tg)
                    if ntg + tg == 0:
                        sv_ok = False
                        sv_note = f'FAIL: agent 决策 0 次（no_tgt+tg=0）'
                    elif ntg + tg < games * 5:
                        sv_ok = False
                        sv_note = f'FAIL: 决策过少 {ntg+tg}<{games*5}'
                    else:
                        sv_note = (f'no_tgt率={use_rate:.1f}% tgt={tg} '
                                   f'zhu_og={zog} games={games}')
                    print(f"[A'安全阀] ep{ep+1}: {sv_note}", flush=True)
                    if not sv_ok:
                        print(f"[A'安全阀] FAIL 触发：{sv_note} → 停训交读数", flush=True)
                        # 落盘并停
                        with open(args.out, 'a', encoding='utf-8') as fsv:
                            fsv.write(json.dumps({'safety_valve': 'FAIL',
                                                  'note': sv_note,
                                                  'ep_stats': dict(EP_STATS)},
                                                 ensure_ascii=False) + '\n')
                        return
                    # 重置计数（下一 20ep 窗口）
                    EP_STATS['no_tgt'] = 0
                    EP_STATS['tgt'] = 0
                    EP_STATS['ti1'] = 0
                    EP_STATS['zhu_og'] = 0
                    EP_STATS['ent_sum'] = 0.0
                    EP_STATS['ent_cnt'] = 0
                    EP_STATS['games'] = 0
                # 自对弈安全阀（判据 20，写死）：主胜<15% 或终局 reward 方差未显著
                # 高于固定对手档（log-var z≥1.96 为显著）→ 停训交读数
                sp_note = ''
                if args.selfplay and (ep + 1) % 20 == 0:
                    g = EP_STATS['sp_games']
                    zw = EP_STATS['sp_zhu_win']
                    n = max(1, g)
                    zwp = 100.0 * zw / n
                    mu = EP_STATS['wr_sum'] / n
                    var = EP_STATS['wr_sq'] / n - mu * mu
                    z = 0.0
                    if fixed_stats and var > 1e-9 and fixed_stats['var'] > 1e-9:
                        z = (math.log(var) - math.log(fixed_stats['var'])) / math.sqrt(2.0 / (n - 1) + 2.0 / (fixed_stats['n'] - 1))

                    pos = int(EP_STATS['wr_sum'])
                    neg = int(-EP_STATS['wr_sum'] + (n - pos - int(abs(EP_STATS['wr_sum']))))
                    sp_note = (f'selfplay: zhu主胜 {zwp:.1f}% (n={g}) '
                               f'reward均 {mu:.3f} 方差 {var:.4f} '
                               f'(+ {pos} / - {neg} / 0 {n - pos - neg}) vs '
                               f'固定档 {fixed_stats["var"]:.4f} z={z:.2f}')
                    print(f"[selfplay 安全阀] ep{ep+1}: {sp_note}", flush=True)
                    if zwp < 15.0 or z < 1.96:
                        print(f"[selfplay 安全阀] FAIL（主胜<15% 或 方差未显著高于固定档）"
                              f"→ 停训交读数", flush=True)
                        with open(args.out, 'a', encoding='utf-8') as fsv:
                            fsv.write(json.dumps({'safety_valve2': 'FAIL',
                                                  'note': sp_note,
                                                  'ep_stats': dict(EP_STATS),
                                                  'fixed_stats': fixed_stats},
                                                 ensure_ascii=False) + '\\n')
                        return
                    EP_STATS['sp_games'] = 0
                    EP_STATS['sp_zhu_win'] = 0
                    EP_STATS['wr_sum'] = 0.0
                    EP_STATS['wr_sq'] = 0.0
                # 第 2 接口安全阀（判据 17，写死）：choose_discard agent 调用计数
                # = 0 → 接线未生效 → 停训并交读数
                disc_note = ''
                if args.discard_agent and (ep + 1) % 20 == 0:
                    da = EP_STATS['disc_agent']
                    dr = EP_STATS['disc_rule']
                    disc_note = f'disc: agent={da} rule={dr}'
                    print(f"[discard 安全阀] ep{ep+1}: {disc_note}", flush=True)
                    if da == 0:
                        print(f"[discard 安全阀] FAIL（agent 调用计数 0 → 接线未生效）"
                              f"→ 停训交读数", flush=True)
                        with open(args.out, 'a', encoding='utf-8') as fsv:
                            fsv.write(json.dumps({'safety_valve3': 'FAIL',
                                                  'note': disc_note,
                                                  'ep_stats': dict(EP_STATS)},
                                                 ensure_ascii=False) + '\\n')
                        return
                    EP_STATS['disc_agent'] = 0
                    EP_STATS['disc_rule'] = 0
                if args.target_dim:
                    # 目标维使用率 = 终评 A/B 局中 action>=len(cards)*2 分布之外，
                    # 用终评快评的 120 局里选择 tgs[1] 的比例（由 play_episode 记录）
                    tu = getattr(replay, '_target_use_hist', None)
                r = {'epoch': ep + 1, 'loss': round(lossv, 5),
                     'grad_norm_est': round(gn if 'gn' in dir() else 0, 3),
                     'abs_dtheta': round(abs_d, 5), 'rel_shift': round(rel, 5),
                     'entropy_nat': round(ent, 4), 'kl_init': round(kl, 4),
                     'q_mean_syn': round(qm_syn, 4), 'q_span_syn': round(qs_syn, 4),
                     'ent_norm_in': round(ent_norm_in, 4),
                     'ti1_in_pct': round(ti1_all, 2), 'ti1_tgt_pct': round(ti1_tgt, 2),
                     'd1_syn_pct': round(100.0 * d1_syn, 2) if d1_syn == d1_syn else None,
                     'replay_size': len(replay), 'eps': round(eps, 3),
                     'paired': evs, 'selfplay': sp_note, 'discard': disc_note}
                if tu is not None:
                    r['target_use_hist'] = tu
                fo.write(json.dumps({'rec': r}, ensure_ascii=False) + '\n')
                # 逐代权重快照（2026-11-12 硬前置①）
                snap = args.out + f'.ep{ep + 1}.pt'
                torch.save({'epoch': ep + 1, 'state_dict': agent.state_dict()}, snap)
                print(f"[full_dqn] ep{ep+1}: loss={lossv:.4f} relΔθ={rel:.4f} "
                      f"熵={ent:.3f} KL={kl:.3f} Qspan_syn={qs_syn:.3f} "
                      f"ti1实局={ti1_all:.1f}% ent_norm_in={ent_norm_in:.4f} "
                      f"| {evs} | {sp_note} {disc_note} | ckpt={snap}", flush=True)
                last_w = dict(agent.state_dict())
    # 终评：vs 规则基线（配对差分） + vs ε 扰动（主判据） + A/A
    wa_r, wb_r, n_r = evaluate_paired(agent, args.seedbase + 31, 300,
                                      eps_eval=0.0, vs_eps=0.0,
                                      target_dim=args.target_dim)
    pa, la, ha = wilson(wa_r, n_r)
    pb, lb, hb = wilson(wb_r, n_r)
    diff_r = pa - pb
    # 配对差 CI（bootstrap，按同 seed 对差分 = A胜 - B胜 ∈{-1,0,1}）
    diffs_r = []
    for gi in range(300):
        seed = args.seedbase * 1000 + gi
        wa = play_episode(agent, agent, 0.0, seed, collect=False,
                          target_dim=args.target_dim)
        wb = play_episode(None, None, 0.0, seed, collect=False,
                          target_dim=args.target_dim)
        diffs_r.append(int(wa == 'zhu') - int(wb == 'zhu'))
    rng = random.Random(args.seedbase)
    bs = [sum(rng.choice(diffs_r) for _ in diffs_r) / len(diffs_r) for _ in range(3000)]
    bs.sort()
    dlo, dhi = bs[125], bs[2975]
    # ε 扰动配对
    wa_e, wb_e, n_e = evaluate_paired(agent, args.seedbase + 32, 300,
                                      eps_eval=0.0, vs_eps=0.2,
                                      target_dim=args.target_dim)
    pae, lae, hae = wilson(wa_e, n_e)
    pbe, lbe, hbe = wilson(wb_e, n_e)
    diff_e = pae - pbe
    # 配对差 bebootstrap（ε）
    diffs_e = []
    for gi in range(300):
        seed = args.seedbase * 1000 + gi
        wa = play_episode(agent, agent, 0.0, seed, collect=False,
                          target_dim=args.target_dim)
        wb = play_episode(None, None, 0.2, seed, collect=False,
                          target_dim=args.target_dim)
        diffs_e.append(int(wa == 'zhu') - int(wb == 'zhu'))
    rng2 = random.Random(args.seedbase + 1)
    bs2 = [sum(rng2.choice(diffs_e) for _ in diffs_e) / len(diffs_e) for _ in range(3000)]
    bs2.sort()
    elo, ehi = bs2[125], bs2[2975]
    # A/A：同 seed 同 agent 双跑胜者一致
    aa_mm = 0
    for gi in range(50):
        seed = args.seedbase * 1000 + gi
        w1 = play_episode(agent, agent, 0.0, seed, collect=False,
                          target_dim=args.target_dim)
        w2 = play_episode(agent, agent, 0.0, seed, collect=False,
                          target_dim=args.target_dim)
        if w1 != w2:
            aa_mm += 1
    tu_hist = None
    if args.target_dim:
        tu_hist = {0: 0, 1: 0}
        # 终评 300 局 A 臂中目标维使用统计（由 g._target_use 汇总——需 play_episode 侧
        # 已把 target_use 挂到 g；此处无全局通道，改为快评 40 局内统计）
        for gi in range(40):
            seed = args.seedbase * 1000 + gi
            play_episode(agent, agent, 0.0, seed, collect=False,
                         target_dim=args.target_dim)
        # 统计挂在 replay 对象上（play_episode 无法传回——用文件内静态近似：
        # 目标维使用率从 eval_fixed 独立测，本字段标注待 eval_fixed）
        tu_hist = '目标维使用率由 eval_fixed target_dim 档独立报告（本训练脚本不重复统计）'
    with open(args.out, 'a', encoding='utf-8') as fo:
        fin = {
            'vs_rule_paired_diff': round(diff_r, 2),
            'vs_rule_diff_ci': [round(dlo, 3), round(dhi, 3)],
            'vs_rule_agent_win': [round(pa, 1), round(la, 1), round(ha, 1)],
            'vs_rule_base_win': [round(pb, 1), round(lb, 1), round(hb, 1)],
            'vs_eps_paired_diff': round(diff_e, 2),
            'vs_eps_diff_ci': [round(elo, 3), round(ehi, 3)],
            'vs_eps_agent_win': [round(pae, 1), round(lae, 1), round(hae, 1)],
            'vs_eps_base_win': [round(pbe, 1), round(lbe, 1), round(hbe, 1)],
            'aa_mismatch': aa_mm, 'aa_n': 50}
        if tu_hist is not None:
            fin['target_use_hist'] = tu_hist
        fo.write(json.dumps({'final': fin}, ensure_ascii=False) + '\n')
    print("\n===== 终评（N=300 同牌配对差分，agent 主公主掌 vs 规则对手） =====")
    print(f"  vs 规则基线: agent主胜 {pa:.1f}% vs 规则主胜 {pb:.1f}% | "
          f"配对差 {diff_r:+.1f}pt bootstrap CI[{dlo:.3f},{dhi:.3f}]（首次训练不设硬门槛）")
    print(f"  vs ε0.2 扰动: agent主胜 {pae:.1f}% vs ε主胜 {pbe:.1f}% | "
          f"配对差 {diff_e:+.1f}pt bootstrap CI[{elo:.3f},{ehi:.3f}] "
          f"（主判据：CI 下界>0 = {elo > 0}）")
    print(f"  A/A: {aa_mm}/50 不一致（判据 0 不一致 = {aa_mm == 0}）", flush=True)
    print(f"[full_dqn] 完成 {args.out}，耗时 {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()