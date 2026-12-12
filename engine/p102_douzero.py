# -*- coding: utf-8 -*-
"""
engine/p102_douzero.py —— DouZero 式真 self-play 训练（Q2 正面尝试）

三要素：
  1) 真 self-play：同一局全部座位由**同一参数化策略（共享网络）**控制产生数据，
     按阵营分 return（地主/农民分开记账）。不是两独立对局交叉验证。
  2) 非平凡网络：state token 序列(561-token tokenizer) → 嵌入均值；动作=7维φ + 牌 token 嵌入；
     拼接后 128-128 MLP 输出 Q 值（DMC：用整局 return 做回归目标）。
  3) 万局规模：--games 10000，checkpoint 2k/5k/10k。

评估（独立臂）：训练后策略单座位(seat0) vs 纯规则 AI，同批 seed 配对胜率 + Wilson CI。
禁止用 self-play 内部胜率当指标。

用法：
  .venv/Scripts/python.exe engine/p102_douzero.py --games 200          # 冒烟
  .venv/Scripts/python.exe engine/p102_douzero.py --games 10000 --ckpt 2000,5000,10000
  .venv/Scripts/python.exe engine/p102_douzero.py --eval-only --model engine/output/dz_final.pt --evals 120
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from engine.mode_doudizhu import DoudizhuGame
from engine.ai import RuleAI
from engine.selfplay import card_info, value_of
from src.tok.tokenizer import Tokenizer

ATK_TRICKS = {'nanman', 'wanjian', 'juedou', 'guohe', 'shunshou', 'huogong', 'jiedao',
              'bingliang', 'lebu', 'tiesuo', 'zhuman', 'qice', 'jieying'}
DEF_CARDS = {'shan', 'tao', 'wuxie'}
SINGLE_TARGET_TRICKS = {'guohe', 'shunshou', 'huogong', 'jiedao', 'bingliang', 'lebu'}
DAMAGE_TRICKS = {'sha', 'juedou'}

# shaping 权重（记入日志可复现）
SHAPE_PLAY = 0.01      # 每出一张牌
SHAPE_DAMAGE = 0.05    # 造成伤害（目标掉血）
SHAPE_HEAL = 0.03      # 自己回血


def state_dict_for(game, p, phase=0):
    """构造与 selfplay.Recorder 同 schema 的 state（用于 tokenizer）。"""
    used = []
    for h in p.history:
        used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
        used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
    used = used[-24:]
    last = None
    lu = getattr(game, 'last_use', None)
    if lu and lu.get('p') is p:
        last = {'c': lu.get('c'), 't': lu.get('t', [])}
    hand = []
    for c in p.hand:
        info = card_info(c)
        info['type'] = c.cardtype
        info['v'] = value_of(c)
        info['u'] = value_of(c)
        hand.append(info)
    st = {
        'gid': 0, 'seat': p.seat, 'name': p.name, 'hp': p.hp, 'maxHp': p.maxHp,
        'identity': p.identity, 'hand': hand,
        'equips': [card_info(c) for c in p.equips.values()],
        'judge': [c.name for c in p.judge_area], 'skills': list(p.skills),
        'used': used, 'lastUsed': last or {},
        'turned': bool(getattr(p, 'turned_over', False)), 'linked': False,
        'marks': {k: v for k, v in dict(getattr(p, 'marks', {})).items() if isinstance(v, int) and v > 0},
        'round': game.roundNumber + 1, 'phase': phase, 'event': 'phaseUse',
        'deck': len(game.pile), 'others': [],
    }
    for q in sorted(game.alive_players(), key=lambda x: x.seat):
        if q is p:
            continue
        o_used = []
        for h in q.history:
            o_used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
            o_used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
        st['others'].append({
            'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp, 'handCount': q.countCards('h'),
            'identity': q.identity, 'dead': not q.alive,
            'equips': [c.name for c in q.equips.values()],
            'judge': [c.name for c in q.judge_area],
            'used': o_used[-24:], 'lastUsed': {},
            'resp': [], 'turned': bool(getattr(q, 'turned_over', False)),
            'linked': False,
            'marks': {k: v for k, v in dict(getattr(q, 'marks', {})).items() if isinstance(v, int) and v > 0},
        })
    return st


def phi7(card):
    """7 维牌级特征（与 p101 对齐）。"""
    n = getattr(card, 'name', '')
    is_sha = 1.0 if n == 'sha' else 0.0
    is_atk = 1.0 if n in ATK_TRICKS else 0.0
    is_def = 1.0 if n in DEF_CARDS else 0.0
    is_eq = 1.0 if getattr(card, 'cardtype', '') == 'equip' else 0.0
    is_other = 1.0 if not (is_sha or is_atk or is_def or is_eq) else 0.0
    num = getattr(card, 'number', None)
    num = 5 if num is None else num
    return [1.0, is_sha, is_atk, is_def, is_eq, is_other, num / 13.0]


class QNet(nn.Module):
    """state = mean(emb)+GRU(used序列末隐) + action_feat(23) → 128 → 128 → Q。

    P102-fix（用户裁定）：原实现只用 emb.mean 把整手牌压成单向量，used/history 序列
    被丢掉，牌的组合结构与对局历史无法表达。此处把 used 牌序列过 GRU 取末隐状态，
    与 mean 池化拼接；不动 MLP 层数、不换载体、不加规模。
    """

    GRU_HID = 32

    def __init__(self, vocab_size, emb_dim=16, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.gru = nn.GRU(emb_dim, self.GRU_HID, batch_first=True)
        self.net = nn.Sequential(
            nn.Linear(emb_dim + self.GRU_HID + emb_dim + 7, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def state_vec(self, ids, used_ids):
        """ids: (T,) state token；used_ids: (U,) 历史牌 token。"""
        mean_v = self.emb(ids).mean(dim=0)
        if used_ids.numel() == 0:
            h = torch.zeros(self.GRU_HID)
        else:
            out, _ = self.gru(self.emb(used_ids).unsqueeze(0))
            h = out[0, -1]
        return torch.cat([mean_v, h])

    def forward(self, state_vec, act_vec):
        # state_vec: (emb+gru,)  act_vec: (N, emb+7)
        n = act_vec.shape[0]
        s = state_vec.unsqueeze(0).expand(n, -1)
        return self.net(torch.cat([s, act_vec], dim=1)).squeeze(1)


class SelfPlayPolicy(RuleAI):
    """全部座位共享同一网络；非目标座位也走同一网络（真 self-play）。"""

    def __init__(self, rng, tok, model, temp=1.0, explore=True, trace=None, phase_counter=None):
        super().__init__(rng=rng)
        self.tok = tok
        self.model = model
        self.temp = temp
        self.explore = explore
        self.trace = trace if trace is not None else []
        self.phase_counter = phase_counter if phase_counter is not None else [0]

    def _state_vec(self, game, p):
        st = state_dict_for(game, p, self.phase_counter[0])
        ids = self.tok.encode_state({'state': st})
        ids = ids[:256]
        # used 历史牌序列 → token ids（走 GRU，表达对局历史与牌序结构）
        used = st.get('used') or []
        uids = []
        for nm in used[-24:]:
            uids.append(self.tok.vocab.get('CARD:' + str(nm), self.tok.vocab.get('[UNK]', 0)))
        return ids, uids

    def _state_forward(self, ids, uids):
        with torch.no_grad():
            sv = self.model.state_vec(torch.tensor(ids, dtype=torch.long),
                                      torch.tensor(uids, dtype=torch.long))
        return sv

    def _card_vec(self, card):
        tag = f"{card.name}{card.number}{ {'spade':'s','club':'c','heart':'h','diamond':'d','none':'n'}.get(card.suit,'n') }"
        tid = self.tok.vocab.get(tag, self.tok.vocab.get('[UNK]', 0))
        with torch.no_grad():
            ce = self.model.emb(torch.tensor([tid], dtype=torch.long)).squeeze(0)
        return torch.cat([ce, torch.tensor(phi7(card), dtype=torch.float32)])

    def use_phase_action(self, game, p):
        self.phase_counter[0] += 1
        cands = []
        for c in list(p.hand):
            n = getattr(c, 'name', '')
            if not self.legal_use(game, p, c):
                continue
            if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
                if not self.legal_targets(game, p, c)[:1]:
                    continue
            if n == 'sha' and game.sha_used_this_turn(p) >= game.sha_use_limit(p):
                continue
            cands.append(c)

        if not cands:
            if game.recorder is not None:
                game.record('chooseToUse', p, 'phaseUse', {'pass': True})
            return False

        sids, uids = self._state_vec(game, p)
        svec = self._state_forward(sids, uids)
        avecs = torch.stack([self._card_vec(c) for c in cands])
        with torch.no_grad():
            q = self.model(svec, avecs)
        if self.explore and self.temp > 0:
            probs = torch.softmax(q / self.temp, dim=0)
            idx = int(torch.multinomial(probs, 1).item())
        else:
            idx = int(torch.argmax(q).item())

        # 记录决策（供 DMC 训练）：state_ids 走 mean，used_ids 走 GRU
        self.trace.append({
            'state_ids': sids,
            'used_ids': uids,
            'act_feats': np.array([[v.item() for v in av] for av in avecs], dtype=np.float32),
            'chosen': idx,
            'identity': getattr(p, 'identity', None),
            'shaping': 0.0,
        })

        pick = cands[idx]
        targets = []
        n = getattr(pick, 'name', '')
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            targets = self.legal_targets(game, p, pick)[:1]
        hp_before = [q.hp for q in game.alive_players()]
        myhp_before = p.hp
        self._play(game, p, ([pick], None), targets)
        # dense shaping
        sh = SHAPE_PLAY
        try:
            hp_after = [q.hp for q in game.alive_players()]
            if sum(hp_after) < sum(hp_before):
                sh += SHAPE_DAMAGE
            if p.hp > myhp_before:
                sh += SHAPE_HEAL
        except Exception:
            pass
        self.trace[-1]['shaping'] = sh
        return True


def wilson(wins, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def train(args, tok, model):
    buf = []
    baseline = {'zhu': 0.0, 'fan': 0.0}
    cnt = {'zhu': 0, 'fan': 0}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = []
    t0 = time.time()
    total_games = args.games
    ckpts = set(int(x) for x in args.ckpt.split(',') if x.strip())

    for i in range(total_games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        trace = []
        strat = SelfPlayPolicy(rng=rng, tok=tok, model=model, temp=args.temp, trace=trace)
        game = DoudizhuGame(rng=rng, strat=strat, mode=args.mode)
        res = game.run_full_game(max_rounds=args.max_rounds)
        winner = res.get('winner')

        # 按阵营分 return（同一局内两阵营都被策略控制）
        dp = 0
        for tr in trace:
            ident = tr['identity']
            if winner is None or ident is None:
                R = 0.0
            else:
                R = (1.0 if winner == ident else -1.0) + tr['shaping']
            tr['R'] = R
            buf.append(tr)
            dp += 1
            if ident in baseline:
                baseline[ident] += R
                cnt[ident] += 1

        # 每 args.update_every 局更新一次
        if len(buf) >= args.batch and (i + 1) % args.update_every == 0:
            idxs = np.random.choice(len(buf), size=args.batch, replace=False)
            states, useds, acts, qs = [], [], [], []
            for j in idxs:
                tr = buf[j]
                states.append(np.array(tr['state_ids'], dtype=np.int64))
                useds.append(np.array(tr.get('used_ids') or [], dtype=np.int64))
                acts.append(torch.tensor(tr['act_feats']))
                qs.append(tr['R'])
            # 逐样本前向（变长 state、变候选数）；state = mean + GRU(used)
            opt.zero_grad()
            loss_sum = 0.0
            cntb = 0
            for k in range(len(idxs)):
                with torch.no_grad():
                    svec = model.state_vec(torch.tensor(states[k], dtype=torch.long),
                                           torch.tensor(useds[k], dtype=torch.long))
                q = model(svec, acts[k])
                target = torch.tensor(qs[k: k + 1], dtype=torch.float32)
                chosen = buf[idxs[k]]['chosen']
                loss = ((q[chosen] - target[0]) ** 2)
                loss_sum += loss.item()
                cntb += 1
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if len(buf) > args.buf_max:
                buf = buf[-args.buf_max:]
            if (i + 1) % 200 == 0 or (i + 1) == total_games:
                avg_loss = loss_sum / max(1, cntb)
                bz = baseline['zhu'] / max(1, cnt['zhu'])
                bf = baseline['fan'] / max(1, cnt['fan'])
                print(f'[train] {i+1}/{total_games} buf={len(buf)} loss={avg_loss:.4f} '
                      f'base_zhu={bz:+.3f} base_fan={bf:+.3f} '
                      f'{(time.time()-t0)/max(1,i+1):.3f}s/game', flush=True)
                log.append({'i': i + 1, 'loss': avg_loss, 'base_zhu': bz, 'base_fan': bf})

        if (i + 1) in ckpts:
            pth = os.path.join(args.out, f'dzg_{i+1}.pt')
            torch.save(model.state_dict(), pth)
            print(f'[ckpt] saved {pth}', flush=True)

    pth = os.path.join(args.out, 'dzg_final.pt')
    torch.save(model.state_dict(), pth)
    print(f'[ckpt] saved final {pth}')
    with open(os.path.join(args.out, 'p102g_train_log.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'log': log,
                   'shaping': {'play': SHAPE_PLAY, 'damage': SHAPE_DAMAGE, 'heal': SHAPE_HEAL},
                   'baseline': {'zhu': baseline['zhu'] / max(1, cnt['zhu']),
                                'fan': baseline['fan'] / max(1, cnt['fan'])}}, f, ensure_ascii=False, indent=1)
    return pth


def evaluate(args, tok, model, games=120, seed_start=0, temp=0.0):
    """评估臂：seat0 参数化策略 vs 其余座位纯规则 AI，同批 seed 配对。"""
    wins = 0
    detail = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        trace = []
        strat = SelfPlayPolicy(rng=rng, tok=tok, model=model, temp=temp, explore=(temp > 0), trace=trace)
        # 非 seat0 走规则 AI：用 seat 分流
        strat_rule = RuleAI(rng=rng)

        class Mixed(type(strat)):
            pass

        # 直接在 SelfPlayPolicy 上分流：seat0 用网络，其他用 RuleAI
        class EvalPolicy(SelfPlayPolicy):
            def use_phase_action(self, game, p):
                if getattr(p, 'seat', -1) == 0:
                    return SelfPlayPolicy.use_phase_action(self, game, p)
                return RuleAI.use_phase_action(self, game, p)

        pol = EvalPolicy(rng=rng, tok=tok, model=model, temp=temp, explore=(temp > 0), trace=trace)
        game = DoudizhuGame(rng=rng, strat=pol, mode=args.mode)
        res = game.run_full_game(max_rounds=args.max_rounds)
        winner = res.get('winner')
        me = None
        for pl in game.players:
            if getattr(pl, 'seat', -1) == 0:
                me = pl
                break
        ident = getattr(me, 'identity', None)
        won = (winner == ident) if winner is not None else None
        if won:
            wins += 1
        detail.append({'seed': seed, 'identity': ident, 'winner': winner, 'won': won})
    p, lo, hi = wilson(wins, games)
    return {'games': games, 'wins': wins, 'winRate': p, 'ci': [lo, hi], 'detail': detail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--update-every', type=int, default=5, dest='update_every')
    ap.add_argument('--buf-max', type=int, default=20000, dest='buf_max')
    ap.add_argument('--ckpt', default='2000,5000,10000')
    ap.add_argument('--max-rounds', type=int, default=200, dest='max_rounds')
    ap.add_argument('--mode', default='binglin', choices=['binglin', 'normal'])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    ap.add_argument('--eval-only', action='store_true', dest='eval_only')
    ap.add_argument('--model', default='')
    ap.add_argument('--evals', type=int, default=120)
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234)
    torch.manual_seed(1234)

    # tokenizer（用 dataset 子集建 vocab）
    recs = []
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bot', 'dataset.jsonl'), encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3000:
                break
            recs.append(json.loads(line))
    tok = Tokenizer.build(recs)
    vocab_size = max(tok.vocab.values()) + 1
    print(f'[init] vocab={len(tok.vocab)} vocab_size={vocab_size}')

    model = QNet(vocab_size)
    if args.eval_only:
        if not args.model:
            print('[eval] 需要 --model')
            return
        model.load_state_dict(torch.load(args.model, map_location='cpu'))
        model.eval()
        res = evaluate(args, tok, model, games=args.evals, seed_start=0, temp=0.0)
        print(f"[eval] seat0策略 vs 规则AI: {res['wins']}/{res['games']} "
              f"胜率={res['winRate']:.3f} CI95={res['ci'][0]:.3f}..{res['ci'][1]:.3f}")
        with open(os.path.join(args.out, 'p102g_eval.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        return

    train(args, tok, model)
    # 训练后评估
    model.eval()
    res = evaluate(args, tok, model, games=args.evals, seed_start=0, temp=0.0)
    print(f"[eval] 训练后 seat0策略 vs 规则AI: {res['wins']}/{res['games']} "
          f"胜率={res['winRate']:.3f} CI95={res['ci'][0]:.3f}..{res['ci'][1]:.3f}")
    with open(os.path.join(args.out, 'p102g_eval.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
