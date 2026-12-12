# -*- coding: utf-8 -*-
"""M1a warm start：监督训练 dt_emb + 候选打分，模仿规则 AI 行为。

加载 v6 qnet（encoder/q_head/pass_bias/emb 全部冻结），只训 dt_emb + 打分，
样本来自 m1a_warmstart_data.py（respond/discard 的规则行为）。
目标：新头从"随机"变"近似规则"，让 M1a-1 有可训练起点（M1a 约定，非终态）。

用法: python src/train/m1a_warmstart.py --data data_rl/m1a_ws.jsonl \
      --out data_rl/m1a_ws_dt.pt --epochs 6
"""
import argparse
import json
import os
import random
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'data_rl', 'm1a_ws.jsonl'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_dt.pt'))
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--resp-w', type=float, default=1.0,
                    help='respond 负例(不出/非首卡)样本权重；>1 提权对抗 91% 常数基线')
    ap.add_argument('--only-dt', action='store_true',
                    help='只返回 dt_emb（增量保存）；否则全 state_dict（strict=False 载回）')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.train.sg2_train import QNet

    # 加载样本
    rows = []
    with open(args.data, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        print("无样本，退出")
        return
    random.shuffle(rows)
    print(f"样本 {len(rows)}（epochs {args.epochs}，bs {args.bs}）")

    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    dev = args.device
    ck = torch.load(os.path.join(ROOT, 'data_rl', 'sg2_v6', 'dqn_final.pt'),
                    map_location=dev)
    qnet.load_state_dict(ck, strict=False)
    qnet.to(dev)
    qnet.train()

    # 冻结旧权重（encoder/q_head/emb/norm/pass_bias），只训 M1a 新参数
    for p in qnet.parameters():
        p.requires_grad = False
    train_params = []
    for name, prm in qnet.named_parameters():
        if name.startswith('m1a_head') or name == 'dt_emb.weight':
            prm.requires_grad = True
            train_params.append(prm)
    print(f"M1a 可训练参数: {sum(x.numel() for x in train_params)}")
    opt = torch.optim.Adam(train_params, lr=args.lr)
    resp_w = args.resp_w

    def lossf(q, lb, sample_w):
        base = torch.nn.functional.cross_entropy(q, lb, reduction='none')
        return (base * sample_w).mean()

    t0 = time.time()
    for ep in range(args.epochs):
        random.shuffle(rows)
        tot, hit = 0.0, 0
        jac_acc = 0.0
        full_acc = 0
        disc_n = 0
        for i in range(0, len(rows), args.bs):
            batch = rows[i:i + args.bs]
            ts = []          # 每种子的 tokens（需按行 pad）
            ms = []
            cand_pos = []
            cand_mask = []
            dts = []
            labels = []
            dss = []
            nums = []
            sw = []
            maxlen = max(len(r['tokens'][0]) for r in batch) if batch else 1
            max_cand = max(r['n_cand'] for r in batch) if batch else 1
            for r in batch:
                toks = r['tokens'][0]
                seqlen = len(toks)
                trow = toks + [0] * (maxlen - seqlen)
                mrow = [1] * seqlen + [0] * (maxlen - seqlen)
                ts.append(trow)
                ms.append(mrow)
                cp = list(r['cand_pos'][0])
                cm = list(r['cand_mask'][0])
                cp = cp + [-1] * (max_cand - len(cp))
                cm = cm + [0] * (max_cand - len(cm))
                cand_pos.append(cp)
                cand_mask.append(cm)
                dts.append(r['decision_type'])
                labels.append(r['label_idx'])
                ds = r.get('discard_set')
                if ds is None:
                    ds = []
                dss.append(list(ds) + [0] * (max_cand - len(ds)))
                nums.append(r.get('num', 1))
                wgt = resp_w if (r['decision_type'] == 1 and r['label_idx'] != 0) else 1.0
                sw.append(wgt)
            T = torch.tensor(ts, dtype=torch.long).to(dev)
            M = torch.tensor(ms, dtype=torch.bool).to(dev)
            CP = torch.tensor(cand_pos, dtype=torch.long).to(dev)
            CM = torch.tensor(cand_mask, dtype=torch.long).to(dev)
            DT = torch.tensor(dts, dtype=torch.long).to(dev)
            LB = torch.tensor(labels, dtype=torch.long).to(dev)
            SW = torch.tensor(sw, dtype=torch.float32).to(dev)
            DS = torch.tensor(dss, dtype=torch.long).to(dev)   # ⑥ discard 集合级标签 (B, max_cand)
            q = qnet(T, M, CP, CM, decision_type=DT)   # (B, max_cand)
            resp_m = DT == 1
            disc_m = DT == 2
            loss = torch.zeros((), device=dev)
            # respond 行：CE（label 是槽内 idx；resp_w 为不出/非首卡提权）
            if resp_m.any():
                qr = q[resp_m]; lr = LB[resp_m]; swr = SW[resp_m]
                base = torch.nn.functional.cross_entropy(qr, lr, reduction='none')
                loss = loss + (base * swr).mean()
            # discard 行：逐牌二分类 BCE（label = 完整弃牌集合，仅统计有效槽）
            if disc_m.any():
                qd = q[disc_m]
                td = DS[disc_m].float()
                cmd = CM[disc_m].float()
                bce = torch.nn.functional.binary_cross_entropy_with_logits(qd, td, reduction='none')
                loss = loss + (bce * cmd).sum() / cmd.sum().clamp(min=1)
                # 集合级训练内指标：top-num Jaccard / 完全命中（口径与离线评估一致）
                d_idx = disc_m.nonzero(as_tuple=True)[0].tolist()
                for row_off, gi in enumerate(d_idx):
                    nk = nums[gi]
                    qrow = qd[row_off]
                    pred_idx = set(qrow.argsort(descending=True)[:nk].tolist())
                    true_idx = set((td[row_off] > 0).nonzero(as_tuple=True)[0].tolist())
                    union = len(pred_idx | true_idx)
                    if union:
                        jac_acc += len(pred_idx & true_idx) / union
                    if pred_idx == true_idx:
                        full_acc += 1
                    disc_n += 1
            opt.zero_grad()
            loss.backward()
            opt.step()
            pred = q.argmax(-1)
            tot += int(resp_m.sum().item())
            hit += int((resp_m & (pred == LB)).sum().item())
        acc = 100 * hit / max(1, tot)
        extra = ""
        if disc_n:
            extra = (f" | respond acc {acc:.1f}% | disc top-num Jaccard "
                     f"{100*jac_acc/disc_n:.1f}% / 完全命中 {100*full_acc/disc_n:.1f}% "
                     f"({disc_n} 样本)")
        print(f"[ws] epoch {ep+1}/{args.epochs} loss {loss.item():.3f} "
              f"({int(tot)} 样本) {time.time()-t0:.0f}s{extra}",
              flush=True)

    qnet.eval()
    save = qnet.dt_emb.weight.detach().cpu().clone() if args.only_dt else qnet.cpu().state_dict()
    torch.save(save, args.out)
    print(f"SAVED {args.out}")


if __name__ == '__main__':
    main()