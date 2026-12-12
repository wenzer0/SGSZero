"""
误差分析：78% 到底是"学到边界了"还是"缺信息"。

看三件事：
  1. 校准：模型说 90% 把握时，实际对多少？
  2. 错误集中在高置信还是低置信？（低置信=边界犹豫，高置信=系统性错）
  3. 错误和手牌里有没有杀有关吗？
"""
import os, sys, json
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import TaskADataset, collate, load_task_a, load_vocab
from model import PolicyNet

DATA = os.environ.get("NN_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")

def main():
    vocab = load_vocab()
    val = load_task_a("val", vocab)
    ds = TaskADataset(val)
    model = PolicyNet(len(vocab), d_model=256, layers=3).cuda()
    # 模型权重统一存在 ROOT/data（train.py 的写死路径），数据集可以在别处
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ckpt = os.path.join(root, "data", "taskA_model.pt")
    model.load_state_dict(torch.load(ckpt))
    model.eval()

    probs, golds = [], []
    with torch.no_grad():
        for i in range(0, len(ds), 256):
            batch = collate([ds[j] for j in range(i, min(i+256, len(ds)))])
            batch = {k: v.cuda() for k, v in batch.items()}
            logits = model(batch["tokens"], batch["mask"], batch["self_pos"])
            p = torch.softmax(logits, -1).cpu()
            probs.append(p); golds.append(batch["label"].cpu())
    probs = torch.cat(probs); golds = torch.cat(golds)
    conf, pred = probs.max(-1)
    correct = (pred == golds)

    print(f"验证集 {len(golds)} 条，准确率 {correct.float().mean()*100:.1f}%\n")

    # 1 校准
    print("=== 校准：说 X% 把握时实际对多少 ===")
    print(f"{'置信区间':>12s} {'样本':>6s} {'实际准确率':>10s}")
    for lo, hi in [(0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,0.9),(0.9,0.95),(0.95,1.01)]:
        m = (conf >= lo) & (conf < hi)
        if m.sum() == 0: continue
        print(f"{lo:.2f}-{hi:.2f}   {m.sum():6d} {correct[m].float().mean()*100:9.1f}%")

    # 2 错误分布
    wrong = ~correct
    print(f"\n=== 错误 {wrong.sum().item()} 条，按置信度分布 ===")
    print(f"  低置信(<0.7) 的错误: {(wrong & (conf<0.7)).sum().item()}")
    print(f"  中置信(0.7-0.9)的错误: {(wrong & (conf>=0.7) & (conf<0.9)).sum().item()}")
    print(f"  高置信(>=0.9)的错误: {(wrong & (conf>=0.9)).sum().item()}   ← 这些是系统性错，不是犹豫")

    # 3 按手牌里有没有杀分组
    print("\n=== 按手牌内容分组 ===")
    sha_id = vocab["CARD:sha"]
    groups = {"手里有杀": [], "手里没杀": []}
    for i, it in enumerate(val):
        has = sha_id in it["tokens"]
        groups["手里有杀" if has else "手里没杀"].append(i)
    for name, idxs in groups.items():
        if not idxs: continue
        idx = torch.tensor(idxs)
        print(f"  {name}: {len(idxs)} 条，准确率 {correct[idx].float().mean()*100:.1f}%")

    # 4 出牌 vs 不出 两类各自的错法
    print("\n=== 两类各自的错法 ===")
    for lab, nm in [(1, "真实出牌"), (0, "真实不出")]:
        m = golds == lab
        print(f"  {nm}: {m.sum().item()} 条，模型判对 {correct[m].float().mean()*100:.1f}%")

if __name__ == "__main__":
    main()
