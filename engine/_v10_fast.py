# -*- coding: utf-8 -*-
"""V10 fast trainer: 512x4 value-head, saves best model + metrics + report.

Proven config from hand-rolled run (~32min to 84.2% @ ep32).
"""
import sys, os, json, torch, importlib, time
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.path.insert(0, '.')

os.environ['NN_DATA'] = 'data_v10'
import src.train.data as D
importlib.reload(D)
vocab = D.load_vocab()
train = D.load_task_a('train', vocab)
val = D.load_task_a('val', vocab)
from src.train.model import PolicyNet
import torch.nn as nn
from torch.utils.data import DataLoader
from src.train.data import TaskADataset, collate

torch.manual_seed(7)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("device:", device, flush=True)
DM, LAY, EPOCHS, BS = 512, 4, 40, 256
model = PolicyNet(len(vocab), d_model=DM, layers=LAY, value_head=True).to(device)
tr = DataLoader(TaskADataset(train), batch_size=BS, shuffle=True, collate_fn=collate, drop_last=False)
va = DataLoader(TaskADataset(val), batch_size=512, shuffle=False, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
lossf = nn.CrossEntropyLoss()
lossv = nn.CrossEntropyLoss()

best, best_ep, best_state = 0.0, 0, None
hist = []
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    model.train()
    tc = tt = 0
    for b in tr:
        b = {k: v.to(device) for k, v in b.items()}
        opt.zero_grad()
        logits, vlogits, vmask = model(b["tokens"], b["mask"], b["self_pos"], b["hand_pos"])
        loss = lossf(logits, b["label"])
        if vmask.any():
            loss = loss + 0.5 * lossv(vlogits[vmask], b["hand_v"][vmask])
        loss.backward()
        opt.step()
        tc += (logits.argmax(-1) == b["label"]).sum().item()
        tt += len(b["label"])
    sched.step()
    model.eval()
    vc = vt = 0
    with torch.no_grad():
        for b in va:
            b = {k: v.to(device) for k, v in b.items()}
            logits, _, _ = model(b["tokens"], b["mask"], b["self_pos"], b["hand_pos"])
            vc += (logits.argmax(-1) == b["label"]).sum().item()
            vt += len(b["label"])
    vacc = 100 * vc / vt
    hist.append({"epoch": ep, "train_acc": 100 * tc / tt, "val_acc": vacc})
    if vacc > best:
        best, best_ep = vacc, ep
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"ep{ep}: train {100*tc/tt:.1f}% val {vacc:.1f}% (best {best:.1f}@ep{best_ep})  {time.time()-t0:.0f}s", flush=True)

print(f"RESULT best {best:.1f}% @ep{best_ep}", flush=True)
torch.save(best_state, 'data_v10/taskA_model.pt')
json.dump({"best_acc": best, "best_epoch": best_ep, "hist": hist[-10:]},
          open('data_v10/taskA_metrics.json', 'w', encoding='utf-8'))
print("SAVED data_v10/taskA_model.pt + metrics", flush=True)