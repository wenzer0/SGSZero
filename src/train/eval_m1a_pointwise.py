# -*- coding: utf-8 -*-
"""M1a-1 逐点一致率评估 v2（集合级 + 基线，配 dt 消融）。

respond：CE 口径（label_idx）acc + 常数基线 + 随机基线 + dt消融
discard ：集合级口径 —— top-num Jaccard / 完全命中 + 常数基线(恒弃第1张?) 
         随机基线(top-num 从 n_cand 均匀抽 num 的期望 Jaccard) + 平均候选/平均num
用法: python src/train/eval_m1a_pointwise.py --data data_rl/m1a_ws_v2.jsonl \
      --ckpt data_rl/m1a_ws_head2b.pt
"""
import argparse, json, math, os, random, sys
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_v2.jsonl'))
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'data_rl', 'm1a_ws_head2b.pt'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--max-n', type=int, default=6000, help='每类型最多评估数')
    args = ap.parse_args()

    import src.train.data as D
    import importlib
    os.environ['NN_DATA'] = os.path.join(ROOT, 'data_v10')
    importlib.reload(D)
    vocab = D.load_vocab()
    from src.train.sg2_train import QNet

    rows = []
    with open(args.data, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"样本 {len(rows)}", flush=True)

    qnet = QNet(len(vocab), self_id=vocab['[SELF]'])
    ck = torch.load(args.ckpt, map_location=args.device)
    qnet.load_state_dict(ck, strict=False)
    qnet.to(args.device)
    qnet.eval()

    def forward(sub, dt_fixed=None):
        random.seed(0); sub = random.sample(sub, min(len(sub), args.max_n))
        ts, ms, cps, cms, dts = [], [], [], [], []
        maxlen = max(len(r['tokens'][0]) for r in sub)
        max_cand = max(r['n_cand'] for r in sub)
        for r in sub:
            toks = r['tokens'][0]; sl = len(toks)
            ts.append(toks + [0]*(maxlen-sl)); ms.append([1]*sl + [0]*(maxlen-sl))
            cp = list(r['cand_pos'][0]); cm = list(r['cand_mask'][0])
            cps.append(cp + [-1]*(max_cand-len(cp))); cms.append(cm + [0]*(max_cand-len(cm)))
            dts.append(r['decision_type'] if dt_fixed is None else dt_fixed)
        T = torch.tensor(ts).to(args.device); M = torch.tensor(ms, dtype=torch.bool).to(args.device)
        CP = torch.tensor(cps).to(args.device); CM = torch.tensor(cms).to(args.device)
        DT = torch.tensor(dts).to(args.device)
        with torch.no_grad():
            q = qnet(T, M, CP, CM, decision_type=DT)
        return q, CM, sub

    # ---------- respond（CE 口径） ----------
    resp = [r for r in rows if r['decision_type'] == 1]
    if resp:
        q, CM, sub = forward(resp)
        lbs = [r['label_idx'] for r in sub]
        pred = q.argmax(-1).tolist()
        acc = sum(1 for p, l in zip(pred, lbs) if p == l) / len(sub)
        from collections import Counter
        const = Counter(lbs).most_common(1)[0][1] / len(sub)
        mnc = sum(r['n_cand'] for r in sub) / len(sub)
        rand = 1.0 / mnc
        q_fix, _, _ = forward(resp, dt_fixed=0)
        pred_fix = q_fix.argmax(-1).tolist()
        acc_fix = sum(1 for p, l in zip(pred_fix, lbs) if p == l) / len(sub)
        print(f"[respond] n={len(sub)} acc={acc*100:.1f}% | 常数基线={const*100:.1f}% "
              f"| 随机基线={rand*100:.1f}% | 平均候选={mnc:.1f} | dt消融差={100*(acc-acc_fix):+.1f}pt",
              flush=True)

    # ---------- discard（集合级口径） ----------
    disc = [r for r in rows if r['decision_type'] == 2]
    if disc:
        q, CM, sub = forward(disc)
        n = len(sub)
        jac = full = 0.0
        jac_fix = full_fix = 0.0
        q_fix, _, _ = forward(disc, dt_fixed=0)
        nums = [r['num'] for r in sub]
        ncs = [r['n_cand'] for r in sub]
        # 随机期望：从 n_cand 均匀抽 num 张，与真实 num 张的期望 Jaccard
        exp_jac = 0.0
        for r in sub:
            nc, nm = r['n_cand'], r['num']
            true_sz = nm
            # E[J]=期望交集/期望并集（近似：假设独立均匀）
            e_i = nm * nm / nc
            e_u = 2 * nm - e_i
            exp_jac += e_i / max(1e-9, e_u)
        exp_jac /= n
        for i, r in enumerate(sub):
            nm = nums[i]
            pred_idx = set(q[i].argsort(descending=True)[:nm].tolist())
            true_idx = {j for j, v in enumerate(r['discard_set']) if v == 1}
            u = len(pred_idx | true_idx)
            if u:
                jac += len(pred_idx & true_idx) / u
            if pred_idx == true_idx:
                full += 1
            predf = set(q_fix[i].argsort(descending=True)[:nm].tolist())
            uf = len(predf | true_idx)
            if uf:
                jac_fix += len(predf & true_idx) / uf
            if predf == true_idx:
                full_fix += 1
        print(f"[discard] n={n} top-num Jaccard={100*jac/n:.1f}% | 完全命中={100*full/n:.1f}% "
              f"| 随机期望Jaccard={100*exp_jac:.1f}% | 平均候选={sum(ncs)/n:.1f} | 平均num={sum(nums)/n:.1f}",
              flush=True)
        print(f"  dt消融：Jaccard {100*jac/n:.1f}%→{100*jac_fix/n:.1f}% | 完全命中 {100*full/n:.1f}%→{100*full_fix/n:.1f}%",
              flush=True)


if __name__ == '__main__':
    main()
