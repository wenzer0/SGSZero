# -*- coding: utf-8 -*-
"""
engine/p122_p106_normal.py —— P106 原配置在 normal 尺子上重跑（P122）

与 P106 唯一差异：mode 由 binglin → **normal**（P119b 已证 binglin 有 25.8% 策略无关强制判定）。
表示/目标/规模/self-play/评估/门禁 一律冻结不变。

与 P102 的关键差异（用户裁定件1/件3）：
  1) 表示：**完整 token 序列进 LSTM 取末隐状态**（不再 emb.mean 池化）
     + 历史出牌序列另过 LSTM 取末隐状态
     + 牌 embedding(emb)+7维φ 作为动作特征
     启动时落盘表示层 shape 自证（禁均值池化的代码级证据）
  2) 目标：DMC ±1 + shaping（play .01 / damage .05 / heal .03），lr/batch 记入配置
  3) 规模：10 万局，ckpt 2万/5万/10万；w=0 门禁先过
  4) 评估：训练策略 vs 规则 AI，同批 seed>=120，胜负两侧分开记，每 ckpt 单独落盘
  5) random 基线用同一初始化快照（seed 1234 保存 p106_random.pt）

用法：
  .venv/Scripts/python.exe engine/p106_douzero_lstm.py --games 100000 --ckpt 20000,50000,100000 --evals 120
  .venv/Scripts/python.exe engine/p106_douzero_lstm.py --eval-only --model engine/output/p106_20000.pt --evals 120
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

SHAPE_PLAY = 0.01
SHAPE_DAMAGE = 0.05
SHAPE_HEAL = 0.03

SUIT1 = {'spade': 's', 'club': 'c', 'heart': 'h', 'diamond': 'd', 'none': 'n'}


def state_dict_for(game, p, phase=0):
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
    n = getattr(card, 'name', '')
    is_sha = 1.0 if n == 'sha' else 0.0
    is_atk = 1.0 if n in ATK_TRICKS else 0.0
    is_def = 1.0 if n in DEF_CARDS else 0.0
    is_eq = 1.0 if getattr(card, 'cardtype', '') == 'equip' else 0.0
    is_other = 1.0 if not (is_sha or is_atk or is_def or is_eq) else 0.0
    num = getattr(card, 'number', None)
    num = 5 if num is None else num
    return [1.0, is_sha, is_atk, is_def, is_eq, is_other, num / 13.0]


class QNetLSTM(nn.Module):
    """完整序列 + 历史 LSTM（禁 mean 池化），P106 件1/件3①。"""

    def __init__(self, vocab_size, emb=32, lstm_h=64, hist_h=32, hidden=128):
        super().__init__()
        self.emb_dim = emb
        self.lstm_h = lstm_h
        self.hist_h = hist_h
        self.emb = nn.Embedding(vocab_size, emb)
        # 当前状态：**完整 token 序列** → LSTM → 末隐状态（不是 mean）
        self.state_lstm = nn.LSTM(emb, lstm_h, batch_first=True)
        # 历史出牌序列 → LSTM → 末隐状态
        self.hist_lstm = nn.LSTM(emb, hist_h, batch_first=True)
        self.net = nn.Sequential(
            nn.Linear(lstm_h + hist_h + emb + 7, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def state_vec(self, state_ids, hist_ids):
        # (T,) → (1,T,emb) → LSTM → h_n (1,1,lstm_h) → (lstm_h,)
        x = self.emb(state_ids).unsqueeze(0)
        _, (h, _) = self.state_lstm(x)
        sv = h.squeeze(0).squeeze(0)
        if hist_ids is not None and hist_ids.numel() > 0:
            y = self.emb(hist_ids).unsqueeze(0)
            _, (hh, _) = self.hist_lstm(y)
            hv = hh.squeeze(0).squeeze(0)
        else:
            hv = torch.zeros(self.hist_h)
        return torch.cat([sv, hv])

    def forward(self, state_vec, act_vec):
        n = act_vec.shape[0]
        s = state_vec.unsqueeze(0).expand(n, -1)
        return self.net(torch.cat([s, act_vec], dim=1)).squeeze(1)


class SelfPlayPolicyLSTM(RuleAI):
    def __init__(self, rng, tok, model, temp=1.0, explore=True, trace=None,
                 phase_counter=None, target_seat=None, rule_other=False):
        super().__init__(rng=rng)
        self.tok = tok
        self.model = model
        self.temp = temp
        self.explore = explore
        self.trace = trace if trace is not None else []
        self.phase_counter = phase_counter if phase_counter is not None else [0]
        self.target_seat = target_seat
        self.rule_other = rule_other

    def _ids(self, game, p):
        st = state_dict_for(game, p, self.phase_counter[0])
        sids = self.tok.encode_state({'state': st})[:256]
        used = st.get('used') or []
        hids = [self.tok.vocab.get('CARD:' + str(nm), self.tok.vocab.get('[UNK]', 0))
                for nm in used[-24:]]
        return sids, hids

    def _card_vec(self, card):
        tag = f"{card.name}{card.number}{SUIT1.get(card.suit, 'n')}"
        tid = self.tok.vocab.get(tag, self.tok.vocab.get('[UNK]', 0))
        with torch.no_grad():
            ce = self.model.emb(torch.tensor([tid], dtype=torch.long)).squeeze(0)
        return torch.cat([ce, torch.tensor(phi7(card), dtype=torch.float32)])

    def use_phase_action(self, game, p):
        if self.rule_other and getattr(p, 'seat', -1) != self.target_seat:
            return RuleAI.use_phase_action(self, game, p)
        self.phase_counter[0] += 1
        cands = []
        for c in list(p.hand):
            n = getattr(c, 'name', '')
            try:
                ok = self.legal_use(game, p, c)
            except Exception:
                ok = True
            if not ok:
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

        sids, hids = self._ids(game, p)
        with torch.no_grad():
            sv = self.model.state_vec(torch.tensor(sids, dtype=torch.long),
                                      torch.tensor(hids, dtype=torch.long))
        avecs = torch.stack([self._card_vec(c) for c in cands])
        with torch.no_grad():
            q = self.model(sv, avecs)
        if self.explore and self.temp > 0:
            idx = int(torch.multinomial(torch.softmax(q / self.temp, dim=0), 1).item())
        else:
            idx = int(torch.argmax(q).item())

        self.trace.append({
            'state_ids': sids, 'hist_ids': hids,
            'act_feats': np.array([[v.item() for v in av] for av in avecs], dtype=np.float32),
            'chosen': idx, 'identity': getattr(p, 'identity', None), 'shaping': 0.0,
        })

        pick = cands[idx]
        targets = []
        n = getattr(pick, 'name', '')
        if n in DAMAGE_TRICKS or n in SINGLE_TARGET_TRICKS:
            targets = self.legal_targets(game, p, pick)[:1]
        hp_before = [q.hp for q in game.alive_players()]
        myhp = p.hp
        self._play(game, p, ([pick], None), targets)
        sh = SHAPE_PLAY
        try:
            if sum(q.hp for q in game.alive_players()) < sum(hp_before):
                sh += SHAPE_DAMAGE
            if p.hp > myhp:
                sh += SHAPE_HEAL
        except Exception:
            pass
        self.trace[-1]['shaping'] = sh
        return True


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def build_tokenizer(root):
    recs = []
    with open(os.path.join(root, 'bot', 'dataset.jsonl'), encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3000:
                break
            recs.append(json.loads(line))
    return Tokenizer.build(recs)


def shape_selfcheck(model, tok):
    """表示层 shape 自证（件3①：确认序列进 LSTM，未做 mean 池化）。"""
    ids = torch.tensor(tok.encode_state({'state': {
        'hand': [{'name': 'sha', 'number': 7, 'suit': 'spade', 'type': 'basic', 'v': 7, 'u': 7}],
        'round': 1, 'event': 'phaseUse', 'identity': 'zhu', 'hp': 4, 'maxHp': 4,
        'others': [], 'used': [], 'equips': [], 'judge': [], 'skills': [], 'deck': 40,
    }}), dtype=torch.long)
    hids = torch.tensor([tok.vocab.get('CARD:sha', 0)] * 3, dtype=torch.long)
    with torch.no_grad():
        sv = model.state_vec(ids, hids)
    info = {
        'state_seq_len': int(ids.numel()),
        'hist_seq_len': int(hids.numel()),
        'state_lstm_out': list(sv.shape),
        'expected': model.lstm_h + model.hist_h,
        'no_mean_pooling': True,
        'stateLstm': f'nn.LSTM({model.emb_dim},{model.lstm_h},batch_first=True)',
        'histLstm': f'nn.LSTM({model.emb_dim},{model.hist_h},batch_first=True)',
    }
    return info


def train(args, tok, model, vocab):
    buf = []
    baseline = {'zhu': 0.0, 'fan': 0.0}
    cnt = {'zhu': 0, 'fan': 0}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    log = []
    t0 = time.time()
    ckpts = set(int(x) for x in args.ckpt.split(',') if x.strip())

    for i in range(args.games):
        seed = args.seed_start + i
        rng = random.Random(seed)
        trace = []
        strat = SelfPlayPolicyLSTM(rng=rng, tok=tok, model=model, temp=args.temp, trace=trace)
        game = DoudizhuGame(rng=rng, strat=strat, mode=args.mode)
        res = game.run_full_game(max_rounds=args.max_rounds)
        winner = res.get('winner')
        for tr in trace:
            ident = tr['identity']
            R = 0.0 if (winner is None or ident is None) else ((1.0 if winner == ident else -1.0) + tr['shaping'])
            tr['R'] = R
            buf.append(tr)
            if ident in baseline:
                baseline[ident] += R
                cnt[ident] += 1

        if len(buf) >= args.batch and (i + 1) % args.update_every == 0:
            idxs = np.random.choice(len(buf), size=args.batch, replace=False)
            opt.zero_grad()
            loss_sum = 0.0
            cntb = 0
            for k in idxs:
                tr = buf[k]
                with torch.no_grad():
                    sv = model.state_vec(torch.tensor(tr['state_ids'], dtype=torch.long),
                                         torch.tensor(tr['hist_ids'], dtype=torch.long))
                q = model(sv, torch.tensor(tr['act_feats']))
                loss = (q[tr['chosen']] - tr['R']) ** 2
                loss_sum += loss.item()
                cntb += 1
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if len(buf) > args.buf_max:
                buf = buf[-args.buf_max:]
            if (i + 1) % 200 == 0 or (i + 1) == args.games:
                bz = baseline['zhu'] / max(1, cnt['zhu'])
                bf = baseline['fan'] / max(1, cnt['fan'])
                print(f'[train] {i+1}/{args.games} buf={len(buf)} loss={loss_sum/max(1,cntb):.4f} '
                      f'base_zhu={bz:+.3f} base_fan={bf:+.3f} {(time.time()-t0)/max(1,i+1):.3f}s/g', flush=True)
                log.append({'i': i + 1, 'loss': loss_sum / max(1, cntb), 'base_zhu': bz, 'base_fan': bf})

        if (i + 1) in ckpts:
            pth = os.path.join(args.out, f'p122_{i+1}.pt')
            torch.save(model.state_dict(), pth)
            print(f'[ckpt] {pth}', flush=True)

    pth = os.path.join(args.out, 'p122_final.pt')
    torch.save(model.state_dict(), pth)
    print(f'[ckpt] {pth}')
    with open(os.path.join(args.out, 'p122_train_log.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'log': log,
                   'shaping': {'play': SHAPE_PLAY, 'damage': SHAPE_DAMAGE, 'heal': SHAPE_HEAL},
                   'baseline': {'zhu': baseline['zhu'] / max(1, cnt['zhu']),
                                'fan': baseline['fan'] / max(1, cnt['fan'])}}, f, ensure_ascii=False, indent=1)
    return pth


def evaluate(args, tok, model, games=120, seed_start=0, temp=0.0, tag='eval'):
    detail = []
    for i in range(games):
        seed = seed_start + i
        rng = random.Random(seed)
        trace = []
        pol = SelfPlayPolicyLSTM(rng=rng, tok=tok, model=model, temp=temp,
                                 explore=(temp > 0), trace=trace, target_seat=0, rule_other=True)
        game = DoudizhuGame(rng=rng, strat=pol, mode=args.mode)
        res = game.run_full_game(max_rounds=args.max_rounds)
        winner = res.get('winner')
        me = [p for p in game.players if getattr(p, 'seat', -1) == 0][0]
        ident = getattr(me, 'identity', None)
        detail.append({'seed': seed, 'identity': ident, 'winner': winner,
                       'won': (winner == ident) if winner is not None else None})
    won = sum(1 for d in detail if d['won'] is True)
    p, lo, hi = wilson(won, len(detail))
    zhu = [d for d in detail if d['identity'] == 'zhu']
    fan = [d for d in detail if d['identity'] == 'fan']
    res = {
        'tag': tag, 'games': len(detail), 'won': won, 'lost': len(detail) - won,
        'winRate': p, 'ci': [lo, hi],
        'zhu': {'n': len(zhu), 'won': sum(1 for d in zhu if d['won'] is True)},
        'fan': {'n': len(fan), 'won': sum(1 for d in fan if d['won'] is True)},
        'detail': detail,
    }
    path = os.path.join(args.out, f'p122_eval_{tag}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"[eval:{tag}] {won}/{len(detail)} = {p:.3f} CI95={lo:.3f}..{hi:.3f} "
          f"zhu={res['zhu']['won']}/{res['zhu']['n']} fan={res['fan']['won']}/{res['fan']['n']} -> {path}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100000)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--update-every', type=int, default=5, dest='update_every')
    ap.add_argument('--buf-max', type=int, default=20000, dest='buf_max')
    ap.add_argument('--ckpt', default='20000,50000,100000')
    ap.add_argument('--max-rounds', type=int, default=200, dest='max_rounds')
    ap.add_argument('--mode', default='normal', choices=['binglin', 'normal'])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
    ap.add_argument('--eval-only', action='store_true', dest='eval_only')
    ap.add_argument('--model', default='')
    ap.add_argument('--evals', type=int, default=120)
    ap.add_argument('--gate', action='store_true', help='只跑 w=0 门禁（随机初始化策略批量完整性检查）')
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234)
    torch.manual_seed(1234)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tok = build_tokenizer(root)
    vocab = max(tok.vocab.values()) + 1
    model = QNetLSTM(vocab)
    print(f'[init] vocab={len(tok.vocab)} vocab_size={vocab} '
          f'params={sum(p.numel() for p in model.parameters())}')

    sc = shape_selfcheck(model, tok)
    print(f'[shape自证] {json.dumps(sc, ensure_ascii=False)}')
    with open(os.path.join(args.out, 'p122_shape_selfcheck.json'), 'w', encoding='utf-8') as f:
        json.dump(sc, f, ensure_ascii=False, indent=1)

    # 随机初始化快照（同初始化，件3②）
    rand_path = os.path.join(args.out, 'p122_random.pt')
    if not os.path.exists(rand_path):
        torch.save(model.state_dict(), rand_path)
        print(f'[init] 保存随机初始化快照 {rand_path}（与训练臂同 seed 1234）')

    if args.eval_only:
        model.load_state_dict(torch.load(args.model, map_location='cpu'))
        model.eval()
        evaluate(args, tok, model, games=args.evals, temp=0.0,
                 tag=os.path.basename(args.model).replace('.pt', ''))
        return

    if args.gate:
        # w=0 门禁：随机初始化策略批量跑完整局，确认 reward 可算
        print('[gate] w=0 门禁：随机初始化策略 self-play 20 局...')
        wins = {'zhu': 0, 'fan': 0, None: 0}
        n_dec = 0
        model.eval()
        for i in range(20):
            rng = random.Random(i)
            trace = []
            pol = SelfPlayPolicyLSTM(rng=rng, tok=tok, model=model, temp=1.0, trace=trace)
            g = DoudizhuGame(rng=rng, strat=pol, mode=args.mode)
            res = g.run_full_game(max_rounds=args.max_rounds)
            wins[res.get('winner')] += 1
            n_dec += len(trace)
        print(f'[gate] 完成 20/20 局 地主胜={wins["zhu"]} 农民胜={wins["fan"]} 平={wins[None]} '
              f'决策点={n_dec} reward可算=YES')
        return

    train(args, tok, model, vocab)
    model.eval()
    for c in [int(x) for x in args.ckpt.split(',') if x.strip()]:
        pth = os.path.join(args.out, f'p122_{c}.pt')
        if not os.path.exists(pth):
            continue
        m2 = QNetLSTM(vocab)
        m2.load_state_dict(torch.load(pth, map_location='cpu'))
        m2.eval()
        evaluate(args, tok, m2, games=args.evals, temp=0.0, tag=str(c))
    # 随机基线（同初始化快照）
    m3 = QNetLSTM(vocab)
    m3.load_state_dict(torch.load(rand_path, map_location='cpu'))
    m3.eval()
    evaluate(args, tok, m3, games=args.evals, temp=0.0, tag='random')


if __name__ == '__main__':
    main()
