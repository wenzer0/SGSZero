"""
任务 A 训练脚本：出牌阶段，出还是不出。

跑之前先跑一遍自检（会自动跑，不用手动分步）：

    python src/train/train.py --check      只看数据体检，不训练
    python src/train/train.py --quick      单批过拟合 + mask 一致性 + 打乱标签对照
    python src/train/train.py              完整流程：体检 → 自检 → 训练 → 评估 → 报告

自检里最关键的两项：
    单批过拟合  取 8 条样本训 200 步，必须到 100%。做不到就是梯度/标签/mask 有 bug。
    打乱标签    把标签随机打乱再训，准确率必须掉到基线附近。掉不下来说明数据泄漏。
"""

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import TaskADataset, collate, load_task_a, load_vocab
from model import PolicyNet

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.environ.get("NN_DATA") or os.path.join(ROOT, "data")


# ---------------------------------------------------------------- 工具

def set_seed(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def confusion(pred, gold, n=2):
    m = [[0] * n for _ in range(n)]
    for p, g in zip(pred, gold):
        m[g][p] += 1
    return m


def prf(cm, n=2):
    """每类的 precision / recall / f1"""
    out = []
    for i in range(n):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"precision": p, "recall": r, "f1": f, "support": sum(cm[i])})
    return out


def macro_f1(cm, n=2):
    return sum(x["f1"] for x in prf(cm, n)) / n


def make_model(vocab, args):
    return PolicyNet(len(vocab), d_model=args.d_model, layers=args.layers,
                     dropout=args.dropout, value_head=getattr(args, "value_head", False),
                     v_nbins=13, state_value=getattr(args, "state_value", False))


# ---------------------------------------------------------------- 数据体检

def check_data(train_items, val_items, vocab):
    print("\n=== 数据体检 ===")
    ok = True

    # 1 id 范围
    V = len(vocab)
    bad = 0
    for it in train_items + val_items:
        bad += sum(1 for t in it["tokens"] if not (0 <= t < V))
    print(f"[1] token id 越界: {bad}  {'OK' if bad == 0 else 'FAIL'}")
    ok &= bad == 0

    # 2 撞局
    gt = {it["gid"] for it in train_items}
    gv = {it["gid"] for it in val_items}
    inter = gt & gv
    print(f"[2] 训练/验证撞局: {len(inter)} 局  {'OK' if not inter else 'FAIL'}")
    ok &= not inter

    # 3 类别分布与基线
    n1 = sum(it["label"] for it in train_items)
    n0 = len(train_items) - n1
    base = max(n1, n0) / len(train_items)
    print(f"[3] 训练集 出牌 {n1} / 不出 {n0}  免费基线（全猜多数类）= {base*100:.1f}%")
    print(f"    验证集 出牌 {sum(it['label'] for it in val_items)} / 不出 "
          f"{len(val_items)-sum(it['label'] for it in val_items)}")

    # 4 重复：集内重复只是"同一局面出现了两次"，正常；跨集重复才是泄漏
    seen = set()
    dup = 0
    for it in train_items:
        key = (tuple(it["tokens"]), it["label"])
        if key in seen:
            dup += 1
        seen.add(key)
    val_keys = {(tuple(it["tokens"]), it["label"]) for it in val_items}
    cross = len(seen & val_keys)
    print(f"[4] 训练集内重复: {dup} 条（同一局面出现两次，正常，仅提示）")
    print(f"    训练/验证跨集重复: {cross} 条  {'OK' if cross == 0 else 'FAIL —— 数据泄漏'}")
    ok &= cross == 0

    # 5 长度
    L = sorted(len(it["tokens"]) for it in train_items)
    print(f"[5] 长度 min/p50/p95/max = {L[0]}/{L[len(L)//2]}/{L[int(len(L)*0.95)]}/{L[-1]}"
          f"  {'OK' if L[int(len(L)*0.95)] <= 128 else 'FAIL'}")
    ok &= L[int(len(L) * 0.95)] <= 128

    # 6 UNK
    unk = vocab["[UNK]"]
    tot = sum(len(it["tokens"]) for it in train_items + val_items)
    nu = sum(it["tokens"].count(unk) for it in train_items + val_items)
    rate = nu / max(1, tot)
    print(f"[6] UNK 率: {rate*100:.4f}%  {'OK' if rate < 0.001 else 'FAIL'}")
    ok &= rate < 0.001

    print(f"=== 体检{'通过' if ok else '有问题'} ===")
    return {"baseline": base, "n_train": len(train_items), "n_val": len(val_items), "ok": ok}


# ---------------------------------------------------------------- 自检

def run_overfit(model, ds, device, steps=200, bs=8):
    """取 8 条样本，反复训，看能不能记住。"""
    print("\n[7] 单批过拟合（8 条样本，200 步，目标 100%）")
    idx = list(range(min(bs, len(ds))))
    batch = collate([ds[i] for i in idx])
    batch = {k: v.to(device) for k, v in batch.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    model.train()
    acc = 0.0
    for i in range(steps):
        opt.zero_grad()
        _o = model(batch["tokens"], batch["mask"], batch["self_pos"])
        logits = _o[0] if isinstance(_o, tuple) else _o
        loss = lossf(logits, batch["label"])
        loss.backward()
        opt.step()
        if (i + 1) % 50 == 0 or i == 0:
            pred = logits.argmax(-1)
            acc = (pred == batch["label"]).float().mean().item()
            print(f"    step {i+1:3d}  loss {loss.item():.4f}  acc {acc*100:.0f}%")
    ok = acc >= 0.99
    print(f"    {'OK' if ok else 'FAIL —— 有 bug：梯度、标签或 mask 不对'}")
    return ok


def run_mask_consistency(model, ds, device):
    """同一条样本，单独推理 vs 混在 padded batch 里推理，结果必须一致。"""
    print("\n[11] padding mask 一致性")
    model.eval()
    with torch.no_grad():
        a = collate([ds[0]])
        _oa = model(a["tokens"].to(device), a["mask"].to(device), a["self_pos"].to(device))
        la = _oa[0] if isinstance(_oa, tuple) else _oa
        b = collate([ds[0], ds[1], ds[2]])
        _ob = model(b["tokens"].to(device), b["mask"].to(device), b["self_pos"].to(device))
        lb = _ob[0] if isinstance(_ob, tuple) else _ob
        diff = (la[0] - lb[0]).abs().max().item()
    ok = diff < 1e-4
    print(f"    单独 vs 混批 的最大差异: {diff:.2e}  {'OK' if ok else 'FAIL'}")
    return ok


def run_shuffle_control(train_items, val_items, vocab, device, args):
    """把标签随机打乱再训，准确率应该掉到基线附近。"""
    print("\n[8] 打乱标签对照（准确率必须掉到基线附近）")
    labels = [it["label"] for it in train_items]
    random.shuffle(labels)
    shuffled = [dict(it, label=l) for it, l in zip(train_items, labels)]

    model = make_model(vocab, args).to(device)
    acc, _, _ = train_loop(model, shuffled, val_items, device, epochs=args.shuffle_epochs,
                           bs=args.bs, lr=args.lr, quiet=True)
    base = max(sum(labels), len(labels) - sum(labels)) / len(labels)
    gap = acc - base
    ok = gap < 0.03
    print(f"    打乱后验证准确率 {acc*100:.1f}%，基线 {base*100:.1f}%，差 {gap*100:+.1f}pt")
    print(f"    {'OK —— 没有数据泄漏' if ok else 'FAIL —— 准确率异常高，怀疑泄漏'}")
    return ok


# ---------------------------------------------------------------- 训练

def train_loop(model, train_items, val_items, device, epochs=30, bs=256, lr=3e-4,
               class_weight=None, patience=5, quiet=False, v_lambda=0.0,
               sv_lambda=1.0):
    tr = DataLoader(TaskADataset(train_items), batch_size=bs, shuffle=True,
                    collate_fn=collate, drop_last=False)
    va = DataLoader(TaskADataset(val_items), batch_size=512, shuffle=False,
                    collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(weight=class_weight)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        tl, tn = 0.0, 0
        use_value = v_lambda > 0 and model.value_head_enabled
        use_sv = sv_lambda > 0 and model.state_value_enabled
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            if use_value and use_sv:
                logits, vlogits, vmask, sv = model(b["tokens"], b["mask"], b["self_pos"],
                                                   b["hand_pos"])
            elif use_value:
                logits, vlogits, vmask = model(b["tokens"], b["mask"], b["self_pos"],
                                               b["hand_pos"])
            elif use_sv:
                logits, sv = model(b["tokens"], b["mask"], b["self_pos"])
            else:
                logits = model(b["tokens"], b["mask"], b["self_pos"])
            loss = lossf(logits, b["label"])
            if use_value:
                vl_ = nn.CrossEntropyLoss()(vlogits[vmask], b["hand_v"][vmask])
                loss = loss + v_lambda * vl_
            if use_sv:
                sl_ = nn.MSELoss()(sv, b["state_value"])
                loss = loss + sv_lambda * sl_
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(b["label"])
            tn += len(b["label"])
        sched.step()

        # 验证
        model.eval()
        preds, golds, vl, vn = [], [], 0.0, 0
        with torch.no_grad():
            for b in va:
                b = {k: v.to(device) for k, v in b.items()}
                _out = model(b["tokens"], b["mask"], b["self_pos"],
                              b["hand_pos"] if use_value else None)
                if isinstance(_out, tuple):
                    logits = _out[0]          # (logits,) / (logits,sv) / (logits,vlogits,vmask[,sv])
                else:
                    logits = _out
                vl += lossf(logits, b["label"]).item() * len(b["label"])
                vn += len(b["label"])
                preds += logits.argmax(-1).cpu().tolist()
                golds += b["label"].cpu().tolist()

        cm = confusion(preds, golds)
        acc = sum(cm[i][i] for i in range(2)) / max(1, len(golds))
        f1 = macro_f1(cm)
        hist.append({"epoch": ep, "train_loss": tl / tn, "val_loss": vl / vn,
                     "val_acc": acc, "val_macro_f1": f1})

        if not quiet:
            print(f"  ep {ep:2d}  train {tl/tn:.4f}  val {vl/vn:.4f}  "
                  f"acc {acc*100:5.1f}%  macroF1 {f1:.3f}")

        if f1 > best_f1:
            best_f1, bad_epochs = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if not quiet:
                    print(f"  验证集连续 {patience} 轮没进步，早停")
                break

    if best_state:
        model.load_state_dict(best_state)
    return hist[-1]["val_acc"], hist, best_f1


# ---------------------------------------------------------------- 评估

def evaluate(model, val_items, device):
    ds = TaskADataset(val_items)
    dl = DataLoader(ds, batch_size=512, shuffle=False, collate_fn=collate)
    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            _out = model(b["tokens"], b["mask"], b["self_pos"])
            logits = _out[0] if isinstance(_out, tuple) else _out
            preds += logits.argmax(-1).cpu().tolist()
            golds += b["label"].cpu().tolist()
    return preds, golds


def report(preds, golds, val_items, base, out_path):
    cm = confusion(preds, golds)
    acc = sum(cm[i][i] for i in range(2)) / len(golds)
    per = prf(cm)
    mf1 = macro_f1(cm)

    lines = []
    lines.append("# 任务 A 训练报告：出牌阶段，出还是不出\n")
    lines.append(f"- 验证集样本：{len(golds)}")
    lines.append(f"- 免费基线（全猜多数类）：**{base*100:.1f}%**")
    lines.append(f"- 模型准确率：**{acc*100:.1f}%**（{(acc-base)*100:+.1f}pt）")
    lines.append(f"- macro-F1：**{mf1:.3f}**\n")

    lines.append("## 混淆矩阵（行=真实，列=预测）\n")
    lines.append("| | 预测不出 | 预测出牌 |")
    lines.append("|---|---|---|")
    lines.append(f"| **真实不出** | {cm[0][0]} | {cm[0][1]} |")
    lines.append(f"| **真实出牌** | {cm[1][0]} | {cm[1][1]} |\n")

    lines.append("## 每类指标\n")
    lines.append("| 类别 | precision | recall | f1 | 样本数 |")
    lines.append("|---|---|---|---|---|")
    for name, x in zip(["不出", "出牌"], per):
        lines.append(f"| {name} | {x['precision']:.3f} | {x['recall']:.3f} | "
                     f"{x['f1']:.3f} | {x['support']} |")
    lines.append("")

    # 13 按手牌张数分组
    lines.append("## 按手牌张数分组（找局部塌陷）\n")
    lines.append("| 手牌张数 | 样本 | 准确率 |")
    lines.append("|---|---|---|")
    buckets = {}
    for p, g, it in zip(preds, golds, val_items):
        k = min(it["n_hand"], 8)
        buckets.setdefault(k, []).append(p == g)
    for k in sorted(buckets):
        v = buckets[k]
        lines.append(f"| {k}{'+' if k == 8 else ''} | {len(v)} | {sum(v)/len(v)*100:.1f}% |")
    lines.append("")

    text = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text, {"acc": acc, "macro_f1": mf1, "cm": cm, "per_class": per}


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只做数据体检")
    ap.add_argument("--quick", action="store_true", help="只做自检（过拟合/mask/打乱标签）")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--shuffle-epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--dup-nosha", type=int, default=1,
                    help="手里没杀的样本重复几倍（缓解局部塌陷）")
    ap.add_argument("--value-head", action="store_true",
                    help="V7: 开启价值头（每张手牌 v 分桶监督）")
    ap.add_argument("--v-lambda", type=float, default=0.5,
                    help="V7: 价值头损失权重 λ，L = L决策 + λ·L价值")
    ap.add_argument("--state-value", action="store_true",
                    help="双网: 开启局面价值头(标量V(s)回归)")
    ap.add_argument("--sv-lambda", type=float, default=1.0,
                    help="局面价值回归 loss 权重")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    vocab = load_vocab()
    print("加载数据 …")
    train_items = load_task_a("train", vocab)
    val_items = load_task_a("val", vocab)
    print(f"  训练 {len(train_items)} / 验证 {len(val_items)}（kind={TASK_A_KIND_NAME()}）")

    info = check_data(train_items, val_items, vocab)
    if args.check:
        return
    if not info["ok"]:
        print("体检没过，先修数据")
        return

    # 手里没杀的样本过采样：这个子集是模型的弱项（基线 60% 只做到 63%）
    if args.dup_nosha > 1:
        sha_id = vocab["CARD:sha"]
        extra = [it for it in train_items if sha_id not in it["tokens"]] * (args.dup_nosha - 1)
        train_items = train_items + extra
        print(f"  没杀的样本重复 {args.dup_nosha} 倍，训练集 {len(train_items)} 条")

    # 类别权重（反频率）—— 不加权重模型会全猜"出牌"
    cw = None
    if not args.no_class_weight:
        n1 = sum(it["label"] for it in train_items)
        n0 = len(train_items) - n1
        w = torch.tensor([len(train_items) / (2 * n0), len(train_items) / (2 * n1)],
                         dtype=torch.float, device=device)
        cw = w
        print(f"  类别权重: 不出 {w[0]:.3f} / 出牌 {w[1]:.3f}")

    if args.quick:
        model = make_model(vocab, args).to(device)
        r1 = run_overfit(model, TaskADataset(train_items), device)
        model2 = make_model(vocab, args).to(device)
        r2 = run_mask_consistency(model2, TaskADataset(val_items), device)
        r3 = run_shuffle_control(train_items, val_items, vocab, device, args)
        print(f"\n自检结果: 过拟合 {r1} / mask {r2} / 打乱标签 {r3}")
        return

    print(f"\n=== 开始训练（{args.epochs} epoch）===")
    model = make_model(vocab, args).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_par/1e6:.2f}M")
    t0 = time.time()
    acc, hist, best_f1 = train_loop(model, train_items, val_items, device,
                                    epochs=args.epochs, bs=args.bs, lr=args.lr,
                                    class_weight=cw, v_lambda=args.v_lambda,
                                    sv_lambda=getattr(args, 'sv_lambda', 1.0))
    print(f"训练耗时 {time.time()-t0:.1f}s")

    preds, golds = evaluate(model, val_items, device)
    text, metrics = report(preds, golds, val_items, info["baseline"],
                           os.path.join(DATA, "taskA_report.md"))
    print("\n" + text)

    with open(os.path.join(DATA, "taskA_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "history": hist, "baseline": info["baseline"],
                   "params": n_par}, f, ensure_ascii=False, indent=2)
    torch.save(model.state_dict(), os.path.join(DATA, "taskA_model.pt"))
    print(f"模型已保存 → data/taskA_model.pt")


def TASK_A_KIND_NAME():
    from data import TASK_A_KIND
    return TASK_A_KIND


if __name__ == "__main__":
    main()
