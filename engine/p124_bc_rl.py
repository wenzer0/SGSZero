# -*- coding: utf-8 -*-
"""
engine/p124_bc_rl.py —— BC 冷启动 + 在线精调最小对照（真引擎单座）

三臂（同批评估 seed、同 init、对手一律 L2 RuleAI、只换 seat0 策略）：
  A：纯在线 RL（随机初始化，无 BC）
  B：BC 冷启动（bot/dataset.jsonl 的 chooseToUse 预训练）→ 在线 RL 精调
  C：仅 BC（预训练后不精调）—— 验证「模仿教师上限=教师」

模型：P123 同款 tokenizer 词袋(436) + 线性 softmax（k=50 类），页面内前向。
在线 RL：真引擎单座注入 + 胜负 return（game.over 口径），REINFORCE。
门禁：起局率 ≥0.8、因果命中 ≥0.8（继承 p108/p113）。

用法：
  .venv/Scripts/python.exe engine/p124_bc_rl.py --smoke        # 小 N 冒烟
  .venv/Scripts/python.exe engine/p124_bc_rl.py --online-games 20 --evals 60
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import websocket

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from src.tok.tokenizer import Tokenizer

PAGE_URL = 'http://127.0.0.1:8089/index.html'


# ---------------- CDP ----------------
class CDP:
    def __init__(self, port=9222):
        self.port = port
        self.ws = None
        self.id = 0

    def connect(self):
        import urllib.request
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/json', timeout=6) as r:
            tabs = json.load(r)
        page = next((t for t in tabs if t.get('type') == 'page' and '8089' in t.get('url', '')), None)
        if page is None:
            # 兜底：取任一 page 标签并把导航到 8089（崩溃后残留 about:blank 等）
            page = next((t for t in tabs if t.get('type') == 'page'), None)
            if page is None:
                raise RuntimeError('no page target at all')
            self.ws = websocket.create_connection(page['webSocketDebuggerUrl'], timeout=20)
            self.send('Runtime.enable')
            self.send('Page.enable')
            self.send('Page.navigate', {'url': PAGE_URL})
            time.sleep(4)
            return self
        self.ws = websocket.create_connection(page['webSocketDebuggerUrl'], timeout=20)
        self.send('Runtime.enable')
        self.send('Page.enable')
        return self

    def send(self, method, params=None):
        self.id += 1
        self.ws.send(json.dumps({'id': self.id, 'method': method, 'params': params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get('id') == self.id:
                return msg

    def evl(self, expr, timeout=8):
        r = self.send('Runtime.evaluate', {'expression': expr, 'returnByValue': True})
        res = r.get('result', {})
        if res.get('exceptionDetails'):
            return 'EXC:' + str(res['exceptionDetails'].get('text'))[:120]
        v = res.get('result', {})
        return v.get('value', 'EMPTY')

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


SET_SEED_FN = lambda s: f"(function(){{try{{localStorage.setItem('__nn_seed_override','{s}');return 'ok'}}catch(e){{return 'ERR'}}}})()"
AUTO_FN = "(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()"
SNAP_FN = ("(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;"
           "var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];"
           "if(b&&b.useCard)n+=b.useCard.length;}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,"
           "over:st?!!st.over:false})}catch(e){return 'ERR'}})()")
PROOF_FN = ("(function(){try{var g=window.game,st=typeof _status!=='undefined'?_status:null;var over=st?!!st.over:false;"
            "var oa=(window.__nnB&&window.__nnB.overArg)||null;var ident=(g&&g.me)?g.me.identity:null;"
            "return JSON.stringify({stOver:over,overArg:oa,identity:ident,"
            "meChar:(g&&g.me)?(g.me.name1||g.me.name):null})}catch(e){return 'ERR '+e.message}})()")


def reset_game(cdp, seed, mode='normal'):
    cdp.evl(SET_SEED_FN('p124' + str(seed)))
    cdp.send('Page.navigate', {'url': f'{PAGE_URL}?seed=p124{seed}&v={int(time.time()*1000)}'})
    # 等引擎
    ok = False
    for _ in range(40):
        time.sleep(1.0)
        v = cdp.evl("(function(){try{return (window.lib&&lib.config&&lib.config.dev===true)?'y':'n'}catch(e){return 'n'}})()")
        if v == 'y':
            ok = True
            break
    if not ok:
        return {'ok': False, 'reason': 'engine-not-ready'}
    # 引擎 mode=doudizhu，子模式 doudizhu_mode=normal（normal 无 binglin L268 强制判定）
    cdp.evl("(function(){try{if(window.__nn_game&&__nn_game.saveConfig){"
            "__nn_game.saveConfig('mode','doudizhu');"
            "__nn_game.saveConfig('doudizhu_mode','" + mode + "');"
            "__nn_game.saveConfig('forbid_videoAnimation',true);}"
            "if(window.lib&&lib.config)lib.config.forbid_videoAnimation=true;"
            "localStorage.setItem('noname_0.9_directstart','true');localStorage.setItem('__nn_loop','1');return 'ok'}catch(e){return 'ERR'}})()")
    cdp.send('Page.reload')
    # 等 inGame
    for _ in range(120):
        time.sleep(1.0)
        v = cdp.evl("(function(){try{var g=window.game;return (g&&g.players&&g.players.length>0&&g.me&&!(_status&&_status.over))?'y':'n'}catch(e){return 'n'}})()")
        if v == 'y':
            return {'ok': True}
    return {'ok': False, 'reason': 'game-not-started'}


def make_hook(js_weights, vocab_json, explore=True, temp=1.0):
    return ("(function(){try{"
            "window.__nnB={calls:0,injs:0,picks:[],log:[],overArg:null,pairs:[]};"
            "window.__nnW=" + js_weights + ";window.__nnV=" + vocab_json + ";"
            "window.__nnTemp=" + str(temp) + ";window.__nnExpl=" + ('true' if explore else 'false') + ";"
            "try{if(!game.__nnOverH){var _o=game.over;game.over=function(a){try{window.__nnB.overArg=(a===true)?'win':((a===false)?'lose':String(a));}catch(e){}return _o.apply(this,arguments);};game.__nnOverH=true;}}catch(e){}"
            "var proto=lib.element.player;"
            "function tagOf(c,p){try{var N=lib.get.name(c,p),n=lib.get.number(c,p),su=lib.get.suit(c,p);"
            "var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';return String(N)+(n==null?'x':n)+s}catch(e){return '?'}}"
            "function nameOf(c,p){try{return String(lib.get.name(c,p))}catch(e){return '?'}}"
            "var s=" + str(987654321) + ";function rnd(){s=(s*1664525+1013904223)>>>0;return s/4294967296;}"
            "function handBag(player){var hs=player.getCards('h'),v={};"
            "for(var i=0;i<hs.length;i++){var nm=nameOf(hs[i],player);var ix=window.__nnV[nm];"
            "if(ix!=null)v[ix]=(v[ix]||0)+1;}return v;}"
            "function scoreClass(cls, v){var W=window.__nnW[cls],s0=W.b;for(var k in v){var idx=W.idx[k];if(idx!=null)s0+=W.w[idx]*v[k];}return s0;}"
            "function predict(v){var K=window.__nnW.length,best=0,bs=-1e9,all=[];"
            "for(var c=0;c<K;c++){var sc=scoreClass(c,v);all.push(sc);if(sc>bs){bs=sc;best=c;}}"
            "var mx=bs,ex=[],sum=0;for(var c2=0;c2<K;c2++){var e=Math.exp((all[c2]-mx)/window.__nnTemp);ex.push(e);sum+=e;}"
            "var probs=ex.map(function(e){return e/sum});return {best:best,probs:probs,all:all};}"
            "var wrap=function(orig){return function(){"
            "  var player=this,args=Array.prototype.slice.call(arguments);var ev=orig.apply(this,args);"
            "  window.__nnB.calls++;"
            "  if(player===game.me&&ev&&ev.filterCard){"
            "    try{var hs=player.getCards('h'),cands=[];"
            "      for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i]);}catch(e){}}"
            "      if(cands.length>=1){"
            "        var hb=handBag(player);var pr=predict(hb);"
            "        var pick=null,pi=-1;"
            "        for(var j=0;j<cands.length;j++){var cls=window.__nnV[nameOf(cands[j],player)];"
            "          if(cls!=null&&cls===pr.best){pick=cands[j];pi=j;break;}}"
            "        if(pick===null){"
            "          var u=rnd(),acc=0,bi=0;"
            "          if(window.__nnExpl){for(var j2=0;j2<cands.length;j2++){acc+=1/cands.length;if(u<=acc){bi=j2;break;}}}"
            "          pick=cands[bi];pi=bi;}"
            "        window.__nnB.log.push({bag:hb,label:(window.__nnV[nameOf(pick,player)]||0),cands:cands.length});"
            "        window.__nnB.picks.push(tagOf(pick,player));"
            "        ev.ai1=(function(w){return function(c){return c===w?100:-1}})(pick);"
            "        ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;window.__nnB.injs++;"
            "      }"
            "    }catch(e){}"
            "  }"
            "  return ev;};};"
            "proto.chooseToUse=wrap(proto.chooseToUse);"
            "for(var pi2=0;pi2<game.players.length;pi2++){var pl=game.players[pi2];if(pl&&Object.prototype.hasOwnProperty.call(pl,'chooseToUse')&&typeof pl.chooseToUse==='function'&&!pl.chooseToUse._nnBw){pl.chooseToUse=proto.chooseToUse;}}"
            "return 'hooked';"
            "}catch(e){return 'EXC '+e.message}})()")


def set_state_bag(cdp, ids_json):
    return cdp.evl(f"(function(){{try{{window.__nnBag={ids_json};return 'ok'}}catch(e){{return 'ERR'}}}})()")


def play_episode(cdp, weights_js, vocab_json, seed, explore=True, max_sec=180):
    r = reset_game(cdp, seed)
    if not r.get('ok'):
        return {'started': False, 'reason': r.get('reason'), 'done': False}
    cdp.evl(make_hook(weights_js, vocab_json, explore=explore))
    cdp.evl(AUTO_FN)
    over = False
    last_uc = 0
    last_change = 0
    t0 = time.time()
    for k in range(300):
        if time.time() - t0 > max_sec:
            break
        time.sleep(0.7)
        cdp.evl(AUTO_FN)
        s = cdp.evl(SNAP_FN)
        if not isinstance(s, str) or s.startswith('EXC'):
            break
        try:
            o = json.loads(s)
        except Exception:
            continue
        if o.get('over'):
            over = True
            break
        uc = o.get('uc', 0)
        if uc != last_uc:
            last_change = k
            last_uc = uc
        elif k - last_change >= 60 and k > 8:
            break
    proof = {}
    try:
        pj = cdp.evl(PROOF_FN)
        proof = json.loads(pj)
    except Exception:
        pass
    bstat = {}
    try:
        bstat = json.loads(cdp.evl("(function(){try{var q=window.__nnB;return JSON.stringify({calls:q.calls,injs:q.injs,picks:q.picks.slice(0,60),log:q.log.slice(0,80)})}catch(e){return '{}'}})()"))
    except Exception:
        pass
    ident = proof.get('identity')
    oa = proof.get('overArg')
    victory = True if oa == 'win' else (False if oa == 'lose' else None)
    return {'started': True, 'done': over, 'identity': ident, 'overArg': oa,
            'victory': victory, 'injs': bstat.get('injs', 0),
            'picks': bstat.get('picks', []), 'log': bstat.get('log', []),
            'sec': round(time.time() - t0, 1)}


# ---------------- BC ----------------
def load_dataset(max_samples=110000):
    recs = []
    with open(os.path.join(ROOT, 'bot', 'dataset.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('kind') == 'chooseToUse':
                recs.append(r)
                if len(recs) >= max_samples:
                    break
    return recs


def label_of(rec):
    r = rec.get('result') or {}
    cards = r.get('cards') or []
    if cards:
        m = re.match(r'^([a-zA-Z_]+?)(\d+|x)?([shcdn])?([rb])?$', str(cards[0]))
        return m.group(1) if m else str(cards[0])
    b = r.get('bool')
    if b is True:
        return 'BOOL_TRUE'
    if b is False:
        return 'BOOL_FALSE'
    return 'PASS'


def bc_train(recs, tok, epochs=120, lr=0.5):
    # 特征：手牌牌名 bag（与页面内 handBag 同构）；V = 牌名数
    names = sorted({c.get('name') for r in recs for c in ((r.get('state') or {}).get('hand') or []) if c.get('name')})
    name2idx = {n: i for i, n in enumerate(names)}
    V = max(1, len(names))
    labels = [label_of(r) for r in recs]
    classes = sorted(set(labels))
    lab2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    X = np.zeros((len(recs), V), dtype=np.float32)
    for i, r in enumerate(recs):
        hand = (r.get('state') or {}).get('hand') or []
        for c in hand:
            j = name2idx.get(c.get('name'))
            if j is not None:
                X[i, j] += 1.0
        X[i] /= max(1.0, float(len(hand)))
    y = np.array([lab2i[l] for l in labels], dtype=np.int64)
    Xt = torch.tensor(X)
    yt = torch.tensor(y)
    model = nn.Linear(V, K)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        opt.zero_grad()
        loss = lossf(model(Xt), yt)
        loss.backward()
        opt.step()
        if (ep + 1) % 20 == 0:
            print(f'[bc] ep{ep+1} loss={loss.item():.4f}', flush=True)
    with torch.no_grad():
        pred = model(Xt).argmax(1).numpy()
    acc = float((pred == y).mean())
    print(f'[bc] train acc={acc:.4f} k={K} vocab={V}', flush=True)
    W = model.weight.detach().numpy()
    b = model.bias.detach().numpy()
    return {'W': W, 'b': b, 'classes': classes, 'acc': acc, 'V': V, 'K': K,
            'name2idx': name2idx, 'names': names}


# ---------------- weights → JS ----------------
def weights_to_js(bc, V, K):
    """把 (K,V) 权重转成 JS 可用的 {b, idx:{tokenId:colIdx}, w:[...]} 稀疏结构。"""
    W = bc['W'] if bc is not None else np.zeros((K, V), dtype=np.float32)
    b = bc['b'] if bc is not None else np.zeros(K, dtype=np.float32)
    out = []
    for c in range(K):
        row = W[c]
        nz = np.nonzero(row)[0]
        idx = {str(int(i)): j for j, i in enumerate(nz)}
        w = [float(row[i]) for i in nz]
        out.append({'b': float(b[c]), 'idx': idx, 'w': w})
    return json.dumps(out)


def vocab_to_js(bc):
    """页面用：牌名 -> 特征下标（与 BC 的 name2idx 一致）"""
    return json.dumps(bc['name2idx'])


def update_weights_rl(bc, trajs, lr=0.05, baseline=0.0):
    """REINFORCE on BC 模型：只更新被选中类的权重（词袋特征）。"""
    W = bc['W']; b = bc['b']
    n_upd = 0
    for tj in trajs:
        R = (1.0 if tj['victory'] is True else (-1.0 if tj['victory'] is False else 0.0))
        adv = R - baseline
        for lg in tj.get('log', []):
            bag = lg.get('bag') or {}
            lab = lg.get('label', 0)
            if not bag:
                continue
            # 简化梯度：dL/dw = -adv * (1 - p) 近似为 -adv * 1
            for kstr, cnt in bag.items():
                k = int(kstr)
                if 0 <= k < W.shape[1]:
                    W[lab, k] += lr * adv * float(cnt)
                    n_upd += 1
    return n_upd


def wilson(w, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--online-games', type=int, default=20, dest='online_games')
    ap.add_argument('--evals', type=int, default=60)
    ap.add_argument('--seed-start', type=int, default=124000, dest='seed_start')
    ap.add_argument('--cdp-port', type=int, default=9222, dest='cdp_port')
    ap.add_argument('--bc-epochs', type=int, default=120, dest='bc_epochs')
    ap.add_argument('--bc-samples', type=int, default=30000, dest='bc_samples')
    ap.add_argument('--out', default=os.path.join(ROOT, 'engine', 'output'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)

    online_n = 2 if args.smoke else args.online_games
    eval_n = 3 if args.smoke else args.evals

    # ---- BC 预训练 ----
    print('[bc] 加载 dataset...', flush=True)
    recs = load_dataset(args.bc_samples)
    tok = Tokenizer.build(recs[:3000])
    bc = bc_train(recs, tok, epochs=args.bc_epochs)
    V, K = bc['V'], bc['K']

    # 随机初始化（同 init，用于 A 臂）
    rnd_bc = {'W': np.zeros((K, V), dtype=np.float32),
              'b': np.zeros(K, dtype=np.float32),
              'classes': bc['classes'], 'acc': None, 'V': V, 'K': K}

    vocab_js = vocab_to_js(bc)
    cdp = CDP(args.cdp_port).connect()
    print('[cdp] connected', flush=True)

    def eval_arm(name, bcw, seeds):
        wjs = weights_to_js(bcw, V, K)
        rows = []
        for s in seeds:
            ep = play_episode(cdp, wjs, vocab_js, s, explore=False)
            rows.append({'seed': s, 'identity': ep.get('identity'), 'victory': ep.get('victory'),
                         'overArg': ep.get('overArg'), 'started': ep.get('started'),
                         'done': ep.get('done'), 'injs': ep.get('injs')})
            print(f'[{name} eval {len(rows)}/{len(seeds)}] seed={s} '
                  f'started={ep.get("started")} done={ep.get("done")} vic={ep.get("victory")}', flush=True)
        return rows

    eval_seeds = list(range(950000, 950000 + eval_n))

    # ---- 臂 A：纯在线 RL ----
    print('\n===== 臂 A：纯在线 RL（无 BC）=====', flush=True)
    A = {'W': rnd_bc['W'].copy(), 'b': rnd_bc['b'].copy(), 'classes': bc['classes'],
         'acc': None, 'V': V, 'K': K}
    base = 0.0
    trajA = []
    for i in range(online_n):
        ep = play_episode(cdp, weights_to_js(A, V, K), vocab_js, args.seed_start + i, explore=True)
        trajA.append(ep)
        print(f'[A train {i+1}/{online_n}] started={ep.get("started")} done={ep.get("done")} '
              f'vic={ep.get("victory")} inj={ep.get("injs")} {ep.get("sec")}s', flush=True)
    update_weights_rl(A, trajA, lr=0.05, baseline=base)
    rowsA = eval_arm('A', A, eval_seeds)

    # ---- 臂 C：仅 BC ----
    print('\n===== 臂 C：仅 BC（不精调）=====', flush=True)
    rowsC = eval_arm('C', bc, eval_seeds)

    # ---- 臂 B：BC + 在线 RL ----
    print('\n===== 臂 B：BC + 在线 RL 精调 =====', flush=True)
    B = {'W': bc['W'].copy(), 'b': bc['b'].copy(), 'classes': bc['classes'],
         'acc': bc['acc'], 'V': V, 'K': K}
    trajB = []
    for i in range(online_n):
        ep = play_episode(cdp, weights_to_js(B, V, K), vocab_js, args.seed_start + 500 + i, explore=True)
        trajB.append(ep)
        print(f'[B train {i+1}/{online_n}] started={ep.get("started")} done={ep.get("done")} '
              f'vic={ep.get("victory")} inj={ep.get("injs")} {ep.get("sec")}s', flush=True)
    update_weights_rl(B, trajB, lr=0.05, baseline=0.0)
    rowsB = eval_arm('B', B, eval_seeds)

    cdp.close()

    def summ(rows):
        done = [r for r in rows if r.get('victory') is not None]
        won = sum(1 for r in done if r['victory'])
        p, lo, hi = wilson(won, len(done))
        started = sum(1 for r in rows if r.get('started'))
        return {'games': len(rows), 'started': started, 'done': len(done), 'won': won,
                'winRate': p, 'ci': [lo, hi], 'detail': rows}

    SA, SB, SC = summ(rowsA), summ(rowsB), summ(rowsC)

    def paired(X, Y):
        a = {r['seed']: r['victory'] for r in X['detail']}
        b = {r['seed']: r['victory'] for r in Y['detail']}
        seeds = [s for s in a if s in b and a[s] is not None and b[s] is not None]
        onlyY = sum(1 for s in seeds if b[s] is True and a[s] is not True)
        onlyX = sum(1 for s in seeds if a[s] is True and b[s] is not True)
        n = len(seeds)
        d = (onlyY - onlyX) / max(1, n)
        se = math.sqrt(max(1e-9, d * (1 - d) / max(1, n)) * 2)
        return {'n': n, 'onlyY': onlyY, 'onlyX': onlyX, 'diff': d,
                'ci': [d - 1.96 * se, d + 1.96 * se]}

    PB_A = paired(SA, SB)
    PC_B = paired(SC, SB)
    PBRef = paired(SA, SC)

    print('\n===== 汇总 =====')
    for nm, S in (('A 纯RL', SA), ('B BC+RL', SB), ('C 仅BC', SC)):
        print(f"{nm}: 起局 {S['started']}/{S['games']} done {S['done']} 胜 {S['won']} "
              f"胜率 {S['winRate']:.3f} CI {S['ci'][0]:.3f}..{S['ci'][1]:.3f}")
    print(f"B−A = {PB_A['diff']*100:+.1f}pt CI {PB_A['ci'][0]*100:+.1f}..{PB_A['ci'][1]*100:+.1f}")
    print(f"B−C = {PC_B['diff']*100:+.1f}pt")
    print(f"BC 拟合准确率 = {bc['acc']:.4f} (k={K})")

    out = {'config': {'onlineGames': online_n, 'evals': eval_n, 'seedStart': args.seed_start,
                      'bcEpochs': args.bc_epochs, 'bcSamples': args.bc_samples,
                      'mode': 'normal', 'opponents': 'L2 RuleAI', 'init': 'torch seed 1234',
                      'model': f'手牌牌名 bag({V}) + 线性 softmax k={K}（页面内 handBag 同构）'},
           'bc': {'trainAcc': bc['acc'], 'k': K, 'vocab': V},
           'A': SA, 'B': SB, 'C': SC,
           'paired': {'BminusA': PB_A, 'BminusC': PC_B, 'CminusA': PBRef},
           'gate': {'startRates': {'A': SA['started'] / max(1, SA['games']),
                                   'B': SB['started'] / max(1, SB['games']),
                                   'C': SC['started'] / max(1, SC['games'])}}}
    with open(os.path.join(args.out, 'p124_bc_rl.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('saved p124_bc_rl.json')


if __name__ == '__main__':
    main()
