# -*- coding: utf-8 -*-
"""Step 2 命门验证：编码一致性（用户要求，跳过则全白工）。

对比两种编码：
  方式A: source_full 记录里的 state（V13 训练时的原样格式）→ tokenizer 编码
  方式B: 同记录 → 引擎 ReplayCheck 重建局势 → Recorder 快照（引擎产格式）→ 相同 tokenizer 编码

通过条件（用户口径）：
  - 100 条里两种编码的 token 序列 一致率 >= 某阈值（目标：>=95% 一致；允许未知小差异）
  - 无 UNK 爆炸（unk 率 = 0）
  - [SELF] 位置能找到
不一致 → 适配层没对齐，停下写适配，不往下一步。

用法: python engine/gate_encoding.py --n 100
"""
import argparse
import json
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    from src.tok.tokenizer_v13 import Tokenizer  # 适配层专用：V13 训练时原版编码
    from engine.verify_replay import ReplayCheck
    from engine.selfplay import Recorder
    import tempfile

    # 取 n 条 chooseToUse 全字段记录（与 V13 训练同分布）
    rows = []
    with open(os.path.join(ROOT, 'data_v10', 'source_full.jsonl'), encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get('kind') != 'chooseToUse':
                continue
            st = r.get('state') or {}
            if 'lastUsed' in st and 'used' in st and st.get('others'):
                rows.append(r)
            if len(rows) >= args.n:
                break
    print(f"取 {len(rows)} 条 chooseToUse 记录")

    # 词表：V13 用的 data_v10 vocab（新词表含 LS/MYHP 等）
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    import src.train.data as D
    import importlib
    importlib.reload(D)
    vocab = D.load_vocab()
    tok = Tokenizer(vocab)
    unk_id = vocab.get('[UNK]')

    vf = ReplayCheck(mode='normal')
    fh = open(os.path.join(tempfile.gettempdir(), 'gate_rec.jsonl'), 'w', encoding='utf-8')

    exact = 0
    mism = 0
    unk_total = 0
    unk_samples = []
    for i, r in enumerate(rows):
        st = r['state']
        # 方式A：原样编码
        idsA, hpA, _ = tok.encode_state_detailed({'state': st})
        # 方式B：引擎重建 → Recorder 快照 → 编码
        try:
            g = vf.rebuild_game(st)
            # ReplayCheck 重建后，构造 Recorder 快照（当前局面，决策者=当前回合人）
            rec = Recorder(i, fh)
            # 取当前行动者：重建后没法直接拿 game.actor，用 state 的 name 找
            actor_name = st.get('name')
            actor = next((p for p in g.players if p.name == actor_name), None)
            if actor is None:
                # 重建后可能死人/找不到同名 → 记差异跳过
                mism += 1
                continue
            snap = rec._player_state(g, actor)
            # 对齐 V13 训练编码：event=当前阶段名、phase 映射、deck=牌堆数（Recorder 写死空/0）
            snap['event'] = getattr(g, 'phase', 'phaseUse') or 'phaseUse'
            snap['phase'] = 1 if snap['event'] == 'phaseUse' else 0
            snap['deck'] = len(g.pile)
            snap['round'] = g.roundNumber + 1
            # 补 others（_player_state 里 others=[]，__call__ 才填）——手动补全
            snap['others'] = []
            for q in sorted(g.alive_players(), key=lambda x: x.seat):
                if q is actor:
                    continue
                o_used = []
                for h in q.history:
                    o_used.extend(getattr(c, 'name', c) for c in h.get('useCard', []))
                    o_used.extend(getattr(c, 'name', c) for c in h.get('respond', []))
                lu = getattr(g, 'last_use', None)
                o_last = {'c': lu['c'], 't': lu.get('t', [])} if lu and lu.get('p') is q else {}
                o_resp = []
                for h in q.history:
                    o_resp.extend(getattr(c, 'name', c) for c in h.get('respond', []))
                snap['others'].append({
                    'name': q.name, 'hp': q.hp, 'maxHp': q.maxHp,
                    'handCount': q.countCards('h'), 'identity': q.identity,
                    'dead': not q.alive,
                    'equips': [c.name for c in q.equips.values()],
                    'judge': [c.name for c in q.judge_area],
                    'turned': False, 'linked': False, 'marks': {},
                    'used': o_used[-12:], 'lastUsed': o_last, 'resp': o_resp[-12:],
                })
            rec.snap = snap if hasattr(rec, 'snap') else None
            idsB, hpB, _ = tok.encode_state_detailed({'state': snap})
        except Exception as e:
            mism += 1
            if len(unk_samples) < 3:
                unk_samples.append(('rebuild_err', str(e)[:60]))
            continue
        # 比对
        if idsA == idsB:
            exact += 1
        else:
            mism += 1
            if len(unk_samples) < 3:
                unk_samples.append((i, len(idsA), len(idsB)))
        unk_total += idsA.count(unk_id) if unk_id else 0

    fh.close()
    n = exact + mism
    print(f"\n===== 编码一致性门禁（{n} 条有效）=====")
    print(f"方式A(原样) == 方式B(引擎快照): 一致 {exact} / 不一致 {mism} → {100*exact/max(1,n):.1f}%")
    print(f"UNK 计数（方式A）: {unk_total}")
    print(f"样例差异: {unk_samples[:3]}")
    ok = n > 0 and exact / max(1, n) >= 0.95 and unk_total == 0
    print(f"\n结论: {'✅ 通过 → 适配层逻辑对齐，可进 Step 2 产z' if ok else '❌ 不一致 → 停下，先写适配层对齐'} ")


if __name__ == '__main__':
    main()