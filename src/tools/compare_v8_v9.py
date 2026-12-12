# -*- coding: utf-8 -*-
"""Fair comparison: V8 vs V9 model on both val sets (same preprocessing)."""
import json, sys, os, torch, importlib

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def load_items(data_dir):
    os.environ['NN_DATA'] = data_dir
    import src.train.data as D
    importlib.reload(D)
    vocab = D.load_vocab()
    items = D.load_task_a('val', vocab)
    return vocab, items


def make_model(ckpt, vocab_size):
    sd = torch.load(ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    from src.train.model import PolicyNet
    m = PolicyNet(vocab_size, d_model=256, layers=3, value_head=True)
    m.load_state_dict(sd)
    m.eval()
    return m


def eval_on(model, items):
    correct = total = pos = neg = 0
    for it in items:
        toks = it['tokens']
        ids = torch.tensor(toks).unsqueeze(0)
        pad = torch.zeros(1, len(toks), dtype=torch.bool)  # no padding, all False
        self_pos = torch.tensor([it['self_pos']])
        hp = torch.tensor(it.get('hand_pos') or [-1], dtype=torch.long).unsqueeze(0)
        hv = torch.tensor(it.get('hand_v') or [0], dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits, vlogits, valid = model(ids, pad, self_pos, hp)
        pred = logits.argmax(-1).item()
        correct += pred == it['label']
        total += 1
        if it['label'] == 1:
            pos += 1
        else:
            neg += 1
    return 100 * correct / max(1, total), pos, neg


def main():
    v8_vocab, v8_val = load_items('data_v8')
    v9_vocab, v9_val = load_items('data_v9')
    print("V8 vocab:", len(v8_vocab), "| V9 vocab:", len(v9_vocab), "| same:", v8_vocab == v9_vocab)

    m8 = make_model('data_v8/taskA_model.pt', len(v8_vocab))
    m9 = make_model('data_v9/taskA_model.pt', len(v9_vocab))

    print(f"V8 val: {len(v8_val)} | V9 val: {len(v9_val)}")
    print("\n=== fair cross-eval (acc%) ===")
    rows = [
        ("V8 model @ V8-val", m8, v8_val),
        ("V8 model @ V9-val", m8, v9_val),
        ("V9 model @ V8-val", m9, v8_val),
        ("V9 model @ V9-val", m9, v9_val),
    ]
    for name, m, items in rows:
        a, p, nn = eval_on(m, items)
        print(f"  {name:<22}: {a:.1f}% (pos {p} / neg {nn})")


if __name__ == '__main__':
    main()