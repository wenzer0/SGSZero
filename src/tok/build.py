"""
把原始记录（bot/dataset.jsonl）编译成训练用的 token 数据集。

产出（默认在 data/ 下）：
    vocab.json   词表
    train.jsonl  训练集，每行 {"gid","kind","tokens":[...],"action":[...]}
    val.jsonl    验证集（按对局切分，不是按记录切——同一局不能同时出现在两边）
    stats.json   统计

用法：
    python src/tok/build.py                     # 全量
    python src/tok/build.py --new-only          # 只用带 event 的新 schema 记录
    python src/tok/build.py --max-len 160       # 过滤超长样本
"""

import argparse
import json
import os
import random
import sys

def state_score(rec):
    """局面分 v(s) ∈ [0,1]，越大对出牌者越利。
    弱监督标签：手牌资产(v特权) + 自己血量 - 敌血 + 装备/手牌优势。"""
    st = rec.get("state") or {}
    hp = st.get("hp")
    maxhp = st.get("maxHp") or max(1, hp or 1)
    hand = st.get("hand") or []
    equips = st.get("equips") or []
    others = st.get("others") or []

    v_sum = 0.0
    for c in hand:
        if isinstance(c, dict):
            v = c.get("v")
            if isinstance(v, (int, float)):
                v_sum += max(0.0, min(v, 10)) / 10.0
            else:
                v_sum += 0.5
        else:
            v_sum += 0.5
    hand_asset = v_sum / max(1, len(hand))

    hp_self = max(0.0, min(1.0, (hp / maxhp) if (hp is not None and maxhp) else 0.5))

    if others:
        avg_e_hp = sum(
            max(0.0, min(1.0, (o.get('hp') or 0) / max(1, (o.get('maxHp') or 1))))
            for o in others if o.get('alive', True)) / len(others)
    else:
        avg_e_hp = 0.5
    enemy_weak = 1.0 - avg_e_hp

    my_eq = len(equips)
    avg_eq = sum(len(o.get('equips') or []) for o in others) / max(1, len(others))
    equip_diff = max(0.0, min(1.0, 0.5 + 0.25 * (my_eq - avg_eq)))

    my_h = len(hand)
    avg_h = sum((o.get('handCount') or 0) for o in others) / max(1, len(others))
    hand_diff = max(0.0, min(1.0, 0.5 + 0.1 * (my_h - avg_h)))

    score = (0.35 * hand_asset + 0.30 * hp_self + 0.20 * enemy_weak
             + 0.10 * equip_diff + 0.05 * hand_diff)
    return max(0.0, min(1.0, score))



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import Tokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def load_records(path, new_only=False):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                bad += 1
                continue
            st = r.get("state") or {}
            # 脏记录：武将或血量还没初始化
            if not st.get("name") or st.get("hp") is None:
                continue
            if not r.get("result"):
                continue
            if new_only and st.get("event") is None:
                continue
            rows.append(r)
    return rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "bot", "dataset.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    ap.add_argument("--new-only", action="store_true", help="只用带 event 字段的新 schema 记录")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=256, help="状态 token 超过这个长度就丢弃")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("读数据 …")
    rows, bad = load_records(args.src, args.new_only)
    print(f"  可用记录 {len(rows)} 条（解析失败 {bad}）")
    if not rows:
        print("没有可用数据")
        return

    print("建词表 …")
    tok = Tokenizer.build(rows)
    print(f"  词表大小 {len(tok.vocab)}")

    # 按对局切分，避免同一局的数据同时进训练和验证
    gids = sorted({r.get("gid") for r in rows})
    rng = random.Random(args.seed)
    rng.shuffle(gids)
    n_val = max(1, int(len(gids) * args.val_ratio))
    val_gids = set(gids[:n_val])

    unk = tok.vocab["[UNK]"]
    stats = {"kept": 0, "dropped_len": 0, "unk_tokens": 0, "total_tokens": 0, "v_labeled_hands": 0}
    lens = []
    act_kinds = {}

    f_train = open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8")
    f_val = open(os.path.join(args.out, "val.jsonl"), "w", encoding="utf-8")

    for r in rows:
        st_ids, hand_pos, hand_v = tok.encode_state_detailed(r)
        if len(st_ids) > args.max_len:
            stats["dropped_len"] += 1
            continue
        act_ids = tok.encode_action(r)
        if not act_ids:
            continue

        item = {"gid": r.get("gid"), "kind": r.get("kind"),
                "tokens": st_ids, "action": act_ids,
                "hand_pos": hand_pos, "hand_v": hand_v,
                "state_value": state_score(r)}
        f = f_val if r.get("gid") in val_gids else f_train
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        if any(v >= 0 for v in hand_v):
            stats["v_labeled_hands"] += 1

        stats["kept"] += 1
        lens.append(len(st_ids))
        for t in st_ids + act_ids:
            stats["total_tokens"] += 1
            if t == unk:
                stats["unk_tokens"] += 1
        act_kinds[r.get("kind")] = act_kinds.get(r.get("kind"), 0) + 1

    f_train.close()
    f_val.close()
    tok.save(os.path.join(args.out, "vocab.json"))

    lens.sort()
    summary = {
        "vocab_size": len(tok.vocab),
        "records": stats["kept"],
        "train_games": len(gids) - n_val,
        "val_games": n_val,
        "dropped_too_long": stats["dropped_len"],
        "unk_rate": round(stats["unk_tokens"] / max(1, stats["total_tokens"]), 6),
        "state_len_avg": round(sum(lens) / max(1, len(lens)), 1),
        "state_len_p50": lens[len(lens) // 2] if lens else 0,
        "state_len_p95": lens[int(len(lens) * 0.95)] if lens else 0,
        "state_len_max": lens[-1] if lens else 0,
        "by_kind": dict(sorted(act_kinds.items(), key=lambda x: -x[1])),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== 完成 ===")
    for k, v in summary.items():
        if k != "by_kind":
            print(f"  {k}: {v}")
    print("  各类型:", summary["by_kind"])

    # 抽一条解码出来给人看
    with open(os.path.join(args.out, "train.jsonl"), encoding="utf-8") as f:
        sample = json.loads(f.readline())
    print("\n=== 样本解码（前 40 个 token）===")
    print("  状态:", " ".join(tok.decode(sample["tokens"])[:40]))
    print("  动作:", " ".join(tok.decode(sample["action"])))


if __name__ == "__main__":
    main()
