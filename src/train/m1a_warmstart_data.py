# -*- coding: utf-8 -*-
"""M1a warm start 数据采集：规则 AI 在 respond/discard 决策上的行为样本。

方法：agent 的 respond/choose_discard 转规则 AI（m1a_on=False 路径），
但包一层记录：state 快照 + decision_type + 规则 AI 选的候选 idx → 存 jsonl。
用途：监督训练 dt_emb（让新头从"模仿规则行为"起步，M1a 约定）。

样本格式（与 M1a 样本 a=(decision_type, cand_idx) 同构）：
  {tokens, cand_pos, cand_mask, decision_type, label_idx}

用法: python src/train/m1a_warmstart_data.py --games 200 --out data_rl/m1a_ws.jsonl
"""
import argparse
import json
import os
import random
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'm1a_ws.jsonl'))
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.tok.tokenizer_v13 import Tokenizer
    from src.train.sg2_train import (QNet, DQNAgent, IdentityStrat, ReplayBuffer,
                                     _snapshot, _enc, DECISION)
    from engine.mode_doudizhu import DoudizhuGame
    from engine.ai import RuleAI

    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'),
                    map_location='cpu')
    qnet.load_state_dict(ck, strict=False)
    qnet.eval()
    tok = Tokenizer(vocab)

    rows = []
    n_resp = n_disc = 0
    for i in range(args.games):
        rng = random.Random(args.seed * 1000 + i)
        base = RuleAI(rng=rng)
        g = DoudizhuGame(rng=rng, strat=base, mode='normal')

        # 记录钩子：包规则 respond/choose_discard，记录 (state, dt, label_idx)
        class Recorder:
            pass
        rec = Recorder()

        orig_respond = RuleAI.respond
        orig_discard = RuleAI.choose_discard

        def collect_respond(game, p, card_spec, prompt='', evt='respond'):
            need = card_spec.get('name')
            snap = _snapshot(game, p)
            st = snap['state']
            hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                            str(c.get('suit') or ''),
                                                            str(c.get('name'))))
            cands = [i for i, h in enumerate(hand_sorted) if h.get('name') == need]
            e = _enc(snap, tok, vocab, 'cpu')
            if e is not None and cands:
                t, m, hp = e
                n_cand = len(cands) + 1
                # 关键：hand_sorted 与 _enc 的 hp（绝对 token 位置）同序 → 候选取 hp[0][ci]
                # hp 硬编码 24 维：手牌 >24 截断（cands 过滤 + n_cand 封顶 24）
                hp_abs = hp[0]
                n_valid = int((hp_abs >= 0).sum())   # hp 实际有效 token 位置数
                cands = [c for c in cands if c < n_valid]   # 候选索引须 < n_valid
                n_cand = min(len(cands) + 1, n_valid + 1)   # +1 不出槽，封顶 n_valid+1
                cand_pos = torch.full((1, n_cand), -1, dtype=torch.long)
                for j, ci in enumerate(cands[:max(0, n_cand - 1)]):
                    cand_pos[0, j] = int(hp_abs[ci].item())
                cand_pos[0, -1] = -2
                cand_mask = torch.ones((1, n_cand), dtype=torch.long)
                # 修复：label 必须反映规则 AI 的真实决策（含 sha 的 aggression 30% 不出负例）
                r_ok = orig_respond(base, game, p, card_spec, prompt, evt)
                label = 0 if r_ok else (n_cand - 1)
                rows.append({
                    'tokens': t.tolist(), 'cand_pos': cand_pos.tolist(),
                    'cand_mask': cand_mask.tolist(),
                    'decision_type': DECISION['respond'],
                    'label_idx': label, 'n_cand': n_cand,
                })
                n_resp_holder = getattr(rec, 'n_resp', 0) + 1
                rec.n_resp = n_resp_holder
                return r_ok
            return orig_respond(base, game, p, card_spec, prompt, evt)

        def collect_discard(game, p, num, area='h', prompt=''):
            snap = _snapshot(game, p)
            st = snap['state']
            hand_sorted = sorted(st['hand'], key=lambda c: (c.get('number') or 0,
                                                            str(c.get('suit') or ''),
                                                            str(c.get('name'))))
            e = _enc(snap, tok, vocab, 'cpu')
            if e is not None and hand_sorted:
                t, m, hp = e
                hp_abs = hp[0]
                n_valid = int((hp_abs >= 0).sum())       # hp 实际有效 token 位置数
                n_h = min(len(hand_sorted), n_valid)     # 候选 = 实际有效位置数
                cand_pos = hp_abs[:n_h].unsqueeze(0).clone()   # 绝对 token 位置
                cand_mask = torch.ones((1, n_h), dtype=torch.long)
                # 规则 AI：低价值先弃（_card_value 升序前 num 张）
                picked_rule = orig_discard(base, game, p, num, area, prompt)
                # ⑥ 集合级目标：label = 完整弃牌集合（逐牌二分类用）
                # 用 (name, number, suit) 三元组精配 hand_sorted，杜绝同名牌错位
                keys = [(h.get('name'), h.get('number'), h.get('suit'))
                        for h in hand_sorted]
                used = set()
                disc_set = [0] * n_h
                for c in picked_rule:
                    k = (c.name, getattr(c, 'number', None), c.suit)
                    ix = next((i for i, kk in enumerate(keys)
                               if kk == k and i not in used and i < n_h), None)
                    if ix is not None:
                        used.add(ix)
                        disc_set[ix] = 1
                # 保真：规则弃的牌若超出候选截断（前 n_h），该样本无完整监督 → 跳过
                if len(used) < len(picked_rule):
                    return picked_rule
                rows.append({
                    'tokens': t.tolist(), 'cand_pos': cand_pos.tolist(),
                    'cand_mask': cand_mask.tolist(),
                    'decision_type': DECISION['discard'],
                    'discard_set': disc_set, 'num': int(num),
                    'n_cand': n_h, 'label_idx': min(next(iter(used), 0), n_h - 1),
                })
                n_disc_holder = getattr(rec, 'n_disc', 0) + 1
                rec.n_disc = n_disc_holder
                # 返回真实弃牌让引擎移除（旧 return [] 造成“从不弃牌”伪状态，
                # 监督样本来自假状态 → 目标污染；必须返回 picked_rule 才真实）
                return picked_rule
            return orig_discard(base, game, p, num, area, prompt)

        base.respond = collect_respond
        base.choose_discard = collect_discard
        agent = DQNAgent(qnet, tok, vocab, ReplayBuffer(8), 'cpu', tau=0.0)
        agent.opp = base
        agent.m1a_on = False   # 决策全走规则（采集规则行为）
        g.strat = IdentityStrat(agent, base)
        g.recorder = None
        try:
            g.run_full_game(max_rounds=100)
        except Exception:
            continue
        n_resp += getattr(rec, 'n_resp', 0)
        n_disc += getattr(rec, 'n_disc', 0)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"===== M1a warm start 数据采集（{args.games} 局）=====")
    print(f"respond 样本 {n_resp} | choose_discard 样本 {n_disc} | 总 {len(rows)}")
    print(f"→ {args.out}")


if __name__ == '__main__':
    main()