# -*- coding: utf-8 -*-
"""P122 修正重评：加载正确的 p122_{c}.pt（原评估 L457 误载 p106_{c}.pt）。不重训。
复用 p122.evaluate，mode=normal、对手 L2 RuleAI、同 120 seed、temp=0。"""
import os, sys, random, json
from types import SimpleNamespace
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.p122_p106_normal import QNetLSTM, build_tokenizer, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'engine', 'output')
random.seed(1234); torch.manual_seed(1234)
tok = build_tokenizer(ROOT); vocab = max(tok.vocab.values()) + 1
args = SimpleNamespace(mode='normal', max_rounds=200, out=OUT)

results = {}
for tag in ('random', '20000', '50000', '100000'):
    m = QNetLSTM(vocab)
    path = os.path.join(OUT, f'p122_{tag}.pt')
    m.load_state_dict(torch.load(path, map_location='cpu'))
    m.eval()
    # 重评写到独立文件名，不覆盖原（错误）评估
    before = os.path.join(OUT, f'p122_eval_{tag}.json')
    eval_tag = f'reval_{tag}'
    r = evaluate(args, tok, m, games=120, seed_start=0, temp=0.0, tag=eval_tag)
    # evaluate 写到 p122_eval_reval_{tag}.json
    results[tag] = {'won': r['won'], 'rate': round(r['winRate'],4), 'ci': [round(x,4) for x in r['ci']],
                    'zhu': r['zhu'], 'fan': r['fan']}

summary = {'note': '修正重评：加载正确 p122_{c}.pt；原 p122_eval_*.json 误载 p106_{c}.pt(binglin旧权重)',
           'results': results}
with open(os.path.join(OUT, 'p122b_reeval_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
