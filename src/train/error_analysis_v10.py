# -*- coding: utf-8 -*-
"""V10 错误分析：假阳性(乱出)在哪类局面、置信度特征、手牌构成。

回答：
1. 校准：模型高置信时对不对（高分错误=系统性错，低分错误=边界犹豫）
2. 假阳性(该不出却出) vs 假阴性(该出却不出) 的置信度分布
3. 错误与手牌构成的关系（有没有闪/桃/无懈时爱乱出？）
"""
import sys, os, torch, importlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')
os.environ['NN_DATA'] = 'data_v10'
import src.train.data as D
importlib.reload(D)
vocab = D.load_vocab()
val = D.load_task_a('val', vocab)
from src.train.model import PolicyNet
from torch.utils.data import DataLoader
from src.train.data import TaskADataset, collate

sd = torch.load('data_v10/taskA_model.pt', map_location='cpu')
if isinstance(sd, dict) and 'model' in sd:
    sd = sd['model']
m = PolicyNet(len(vocab), d_model=512, layers=4, value_head=True)
m.load_state_dict(sd)
m.eval()

va = DataLoader(TaskADataset(val), batch_size=512, shuffle=False, collate_fn=collate)

# 收集
import collections
bins = collections.defaultdict(lambda: [0, 0])   # conf-bin -> [correct, total]
fp_cards, fn_cards, tp_cards = collections.Counter(), collections.Counter(), collections.Counter()
fp_handsize = collections.Counter()
fp_samples = []
with torch.no_grad():
    for b in va:
        logits, _, _ = m(b['tokens'], b['mask'], b['self_pos'], b['hand_pos'])
        probs = logits.softmax(-1)
        conf, pred = probs.max(-1)
        for i in range(len(b['label'])):
            lab = b['label'][i].item()
            p = pred[i].item()
            c = conf[i].item()
            bbin = min(int(c * 10), 9)
            bins[bbin][0] += p == lab
            bins[bbin][1] += 1
            it = va.dataset.items[i]
            # 手牌构成（用 tokens 里的 CARD 段简化：直接取 hand 名称难，用 n_hand + label）
            if lab == 1 and p == 0:
                fn_cards[it['n_hand']] += 1
            elif lab == 0 and p == 1:
                fp_cards[it['n_hand']] += 1
                fp_handsize[it['n_hand']] += 1
                if len(fp_samples) < 2:
                    fp_samples.append(it)

print("=== 1) 置信度校准（说 X 把握时实际对多少）===")
for bbin in range(10):
    corr, tot = bins[bbin]
    if tot:
        print(f"  conf {bbin/10:.1f}-{(bbin+1)/10:.1f}: {corr}/{tot} = {100*corr/tot:.0f}%")
print("\n=== 2) 假阳性(乱出)/假阴性(漏出) 按手牌数 ===")
allhands = sorted(set(list(fp_cards.keys()) + list(fn_cards.keys()) + [1,2,3,4,5,6,7]))
for h in allhands:
    print(f"  手牌{h}: 乱出 {fp_cards.get(h,0)} | 漏出 {fn_cards.get(h,0)}")

print("\n=== 汇总 ===")
print(f"假阳性(乱出)总数 {sum(fp_cards.values())} | 假阴性(漏出)总数 {sum(fn_cards.values())}")
print(f"结论待解读: 乱出集中在手牌多还是少？置信度上限是否高(系统性错)？")