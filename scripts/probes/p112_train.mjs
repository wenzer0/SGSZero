// p112_train.mjs —— 真引擎强表示训练：手牌 tag 序列 + 历史 LSTM + 7 维 φ → MLP
// 页面内跑 LSTM 前向（权重由 Node 扁平化注入）；Node 侧做截断 BPTT 更新 + 9 实例共享权重。
// 规模：9 实例 × 56 局 = 504 局；内置评估臂：训练后策略 vs 规则 AI，独立起局 60 局。
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
import { LSTMNet, V, VOCAB_SIZE } from './p112_lstm.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const INSTANCE = parseInt(process.env.INSTANCE_ID || '1', 10);
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N = parseInt(process.env.N_GAMES || '56', 10);
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const MODE = process.env.MODE || 'train';   // train | eval | evalzero
const LR = parseFloat(process.env.LR || '0.01');
const TEMP = parseFloat(process.env.TEMP || '1.0');
const SYNC_EVERY = parseInt(process.env.SYNC_EVERY || '20', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const LOG = `p112_${MODE}_i${INSTANCE}.log`;
const ARM = process.env.ARM || (MODE === 'eval' ? (process.env.EVAL_MODEL || 'shared') : 'train');
const COLLECT = MODE === 'eval' ? `p112_eval_${ARM}_i${INSTANCE}.json` : `p112_${MODE}_i${INSTANCE}.json`;
const SHARED = 'p112_shared.json';
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(`[i${INSTANCE}] ` + l); };

const EMB = 16, H = 32, MLP = 128, DIM = 2 * H + EMB + 7;
// 参数扁平化偏移
const OFF = {};
(function(){ let o = 0;
  OFF.emb = o; o += VOCAB_SIZE * EMB;
  OFF.Wx = o; o += 4 * H * EMB;
  OFF.Wh = o; o += 4 * H * H;
  OFF.b = o; o += 4 * H;
  OFF.Wx2 = o; o += 4 * H * EMB;
  OFF.Wh2 = o; o += 4 * H * H;
  OFF.b2 = o; o += 4 * H;
  OFF.W1 = o; o += MLP * DIM;
  OFF.b1 = o; o += MLP;
  OFF.W2 = o; o += MLP * MLP;
  OFF.b2m = o; o += MLP;
  OFF.W3 = o; o += MLP;
  OFF.b3 = o; o += 1;
} )();
const TOTAL = OFF.b3 + 1;

function flatten(net) {
  const p = new Float64Array(TOTAL);
  const put = (off, arr) => { for (let i = 0; i < arr.length; i++) p[off + i] = arr[i]; };
  put(OFF.emb, net.emb); put(OFF.Wx, net.Wx); put(OFF.Wh, net.Wh); put(OFF.b, net.b);
  put(OFF.Wx2, net.Wx2); put(OFF.Wh2, net.Wh2); put(OFF.b2, net.b2);
  put(OFF.W1, net.W1); put(OFF.b1, net.b1); put(OFF.W2, net.W2); put(OFF.b2m, net.b2m);
  put(OFF.W3, net.W3); put(OFF.b3, net.b3);
  return Array.from(p);
}

// 页面内前向（精简版，仅 forward）
function pageForwardJS() {
  return `
    window.__nnFwd=function(P,stateIds,histIds,actFeats){
      var EMBp=16,Hp=32,MLPp=128,DIM=2*Hp+EMBp+7;
      var OFF=${JSON.stringify(OFF)}, VOC=${VOCAB_SIZE};
      function emb(id){var a=new Float64Array(EMBp);for(var e=0;e<EMBp;e++)a[e]=P[OFF.emb+id*EMBp+e];return a;}
      function lstm(ids,Wx,Wh,b){
        var h=new Float64Array(Hp),c=new Float64Array(Hp);
        for(var t=0;t<ids.length;t++){
          var x=emb(ids[t]),z=new Float64Array(4*Hp);
          for(var g=0;g<4*Hp;g++){var s=b[g];
            for(var e=0;e<EMBp;e++)s+=Wx[g*EMBp+e]*x[e];
            for(var k=0;k<Hp;k++)s+=Wh[g*Hp+k]*h[k];
            z[g]=s;}
          var ni=new Float64Array(Hp),nf=new Float64Array(Hp),no=new Float64Array(Hp),ng=new Float64Array(Hp),nc=new Float64Array(Hp),nh=new Float64Array(Hp);
          for(var k2=0;k2<Hp;k2++){
            ni[k2]=1/(1+Math.exp(-z[k2]));nf[k2]=1/(1+Math.exp(-z[Hp+k2]));no[k2]=1/(1+Math.exp(-z[2*Hp+k2]));ng[k2]=Math.tanh(z[3*Hp+k2]);
            nc[k2]=nf[k2]*c[k2]+ni[k2]*ng[k2];nh[k2]=no[k2]*Math.tanh(nc[k2]);}
          h=nh;c=nc;
        }
        return {h:h,c:c};
      }
      var Wx=Array.prototype.slice.call(P,OFF.Wx,OFF.Wx+4*Hp*EMBp);
      var Wh=Array.prototype.slice.call(P,OFF.Wh,OFF.Wh+4*Hp*Hp);
      var b=Array.prototype.slice.call(P,OFF.b,OFF.b+4*Hp);
      var Wx2=Array.prototype.slice.call(P,OFF.Wx2,OFF.Wx2+4*Hp*EMBp);
      var Wh2=Array.prototype.slice.call(P,OFF.Wh2,OFF.Wh2+4*Hp*Hp);
      var b2=Array.prototype.slice.call(P,OFF.b2,OFF.b2+4*Hp);
      var W1=Array.prototype.slice.call(P,OFF.W1,OFF.W1+MLPp*DIM);
      var b1=Array.prototype.slice.call(P,OFF.b1,OFF.b1+MLPp);
      var W2=Array.prototype.slice.call(P,OFF.W2,OFF.W2+MLPp*MLPp);
      var b2m=Array.prototype.slice.call(P,OFF.b2m,OFF.b2m+MLPp);
      var W3=Array.prototype.slice.call(P,OFF.W3,OFF.W3+MLPp);
      var b3=P[OFF.b3];
      var s=lstm(stateIds.length?stateIds:[1],Wx,Wh,b);
      var hh=lstm(histIds.length?histIds:[1],Wx2,Wh2,b2);
      var q=[];
      for(var n=0;n<actFeats.length;n++){
        var inp=new Float64Array(DIM);
        for(var k3=0;k3<Hp;k3++)inp[k3]=s.h[k3];
        for(var k4=0;k4<Hp;k4++)inp[Hp+k4]=hh.h[k4];
        for(var k5=0;k5<EMBp+7;k5++)inp[2*Hp+k5]=actFeats[n][k5];
        var p1=new Float64Array(MLPp);
        for(var u=0;u<MLPp;u++){var t1=b1[u];for(var k6=0;k6<DIM;k6++)t1+=W1[u*DIM+k6]*inp[k6];p1[u]=t1>0?t1:0;}
        var p2=new Float64Array(MLPp);
        for(var u2=0;u2<MLPp;u2++){var t2=b2m[u2];for(var k7=0;k7<MLPp;k7++)t2+=W2[u2*MLPp+k7]*p1[k7];p2[u2]=t2>0?t2:0;}
        var t3=b3;for(var k8=0;k8<MLPp;k8++)t3+=W3[k8]*p2[k8];
        q.push(t3);
      }
      return q;
    };`;
}

async function evlPage(expression) {
  let list;
  try { const ac = new AbortController(); const t = setTimeout(() => ac.abort(), 8000);
    const resp = await fetch('http://127.0.0.1:' + CDP_PORT + '/json', { signal: ac.signal }); clearTimeout(t); list = await resp.json();
  } catch (e) { return 'EVL-TIMEOUT'; }
  const page = list.find(tm => tm.type === 'page' && tm.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  try { await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 8000); }); } catch (e) { return 'EVL-TIMEOUT'; }
  await sleep(400);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await Promise.race([send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 8000))]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 160);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'ok'}catch(e){return 'ERR'}})()`;
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zA=g.zhu.isAlive();v=(g.me===g.zhu)?zA:!zA;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,over:over,victory:v})}catch(e){return 'ERR'}})()`;
const PROOF_FN = `(function(){try{var g=window.game,st=typeof _status!=='undefined'?_status:null;var over=st?!!st.over:false;var vic=null;
  if(over&&g&&g.zhu&&g.me){try{var zA=g.zhu.isAlive();vic=(g.me===g.zhu)?zA:!zA;}catch(e){}}
  var used=[];if(g&&g.me&&g.me.actionHistory){for(var i=0;i<g.me.actionHistory.length;i++){var b=g.me.actionHistory[i];if(b&&b.useCard)for(var j=0;j<b.useCard.length;j++){var e=b.useCard[j];var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null);used.push(cc?(String(cc.name)+(cc.number!=null?cc.number:'')):'?');}}}
  return JSON.stringify({stOver:over,victory:vic,identity:(g&&g.me)?g.me.identity:null,meChar:(g&&g.me)?(g.me.name1||g.me.name):null,used:used.slice(0,60)})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;

// 注入 hook（含 LSTM 前向；记录决策供 Node 反向）
function makeHook(explore) {
  return `(function(){try{
    ${pageForwardJS()}
    if(!window.__nnH){ window.__nnH={calls:0,injs:0,picks:[],log:[],wset:false}; }
    window.__nnExpl=${explore};
    var proto=lib.element.player;
    var ATK=['nanman','wanjian','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo','zhuman','qice','jieying'];
    var DEF=['shan','tao','wuxie'];
    var EQ=['zhangba','qilin','guanshi','fangtian','qinglong','qinggang','chitu','dilu','zhuahuang','hanbing','cixiong','guding','renwang','tengjia','baiyin','jueying','muniu','zhuge','bagua'];
    var Vm=${JSON.stringify(Object.fromEntries(V))};
    function tid(tag){ return (Vm[tag]!=null)?Vm[tag]:1; }
    function nm(c,p){try{return String(lib.get.name(c,p))}catch(e){return ''}}
    function num(c,p){try{var n=lib.get.number(c,p);return (n==null)?5:n}catch(e){return 5}}
    function tagOf(c,p){try{var N=lib.get.name(c,p),n=lib.get.number(c,p);return String(N)+(n==null?'x':n)}catch(e){return '?'}}
    function phi(c,p){var N=nm(c,p);var isSha=N==='sha'?1:0,isAtk=ATK.indexOf(N)>=0?1:0,isDef=DEF.indexOf(N)>=0?1:0,isEq=EQ.indexOf(N)>=0?1:0;var isOther=(!isSha&&!isAtk&&!isDef&&!isEq)?1:0;return [1,isSha,isAtk,isDef,isEq,isOther,num(c,p)/13];}
    var s=${987654321 + INSTANCE * 7919}; function rnd(){s=(s*1664525+1013904223)>>>0;return s/4294967296;}
    var wrap=function(orig){return function(){
      var player=this,args=Array.prototype.slice.call(arguments);
      var ev=orig.apply(this,args);
      window.__nnH.calls++;
      if(player===game.me&&ev&&ev.filterCard){
        try{
          var hs=player.getCards('h'),cands=[];
          for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i]);}catch(e){}}
          if(cands.length>=1&&window.__nnP){
            var stateIds=[],histIds=[];
            for(var h1=0;h1<hs.length;h1++) stateIds.push(tid(tagOf(hs[h1],player)));
            stateIds.push(tid('CTX:'+(player.identity==='zhu'?'zhu':'fan')));
            stateIds.push(tid('CTX:hp'+Math.max(1,Math.min(3,player.hp))));
            stateIds.push(tid('CTX:r'+Math.max(1,Math.min(3,game.roundNumber))));
            var used=[];if(player.history){for(var hi=0;hi<player.history.length;hi++){var uu=player.history[hi].get?player.history[hi].get('useCard'):null;if(uu)for(var u2=0;u2<uu.length;u2++)used.push(uu[u2]);}}
            for(var u3=Math.max(0,used.length-12);u3<used.length;u3++){try{histIds.push(tid(String(lib.get.name(used[u3],player))+(lib.get.number(used[u3],player)!=null?lib.get.number(used[u3],player):'')));}catch(e){histIds.push(1);}}
            var acts=[];var cardIds=[];
            for(var j=0;j<cands.length;j++){var af=new Float64Array(23);
              for(var e0=0;e0<16;e0++) af[e0]=window.__nnP[${OFF.emb}+ (tid(tagOf(cands[j],player))*16) + e0];
              var ph=phi(cands[j],player);for(var f0=0;f0<7;f0++) af[16+f0]=ph[f0];
              acts.push(af);cardIds.push(tid(tagOf(cands[j],player)));}
            var q=window.__nnFwd(window.__nnP,stateIds,histIds,acts);
            var mx=-1e9;for(var j1=0;j1<q.length;j1++)if(q[j1]>mx)mx=q[j1];
            var ex=[],sum=0;for(var j2=0;j2<q.length;j2++){var ee=Math.exp((q[j2]-mx)/1.0);ex.push(ee);sum+=ee;}
            var probs=ex.map(function(e){return e/sum});
            var pick=0;
            if(window.__nnExpl){var uu2=rnd(),acc=0;for(var j3=0;j3<probs.length;j3++){acc+=probs[j3];if(uu2<=acc){pick=j3;break;}}}
            else{var bi=0;for(var j4=1;j4<q.length;j4++)if(q[j4]>q[bi])bi=j4;pick=bi;}
            window.__nnH.log.push({stateIds:stateIds,histIds:histIds,acts:Array.from(acts).map(function(a){return Array.from(a)}),cardIds:cardIds,chosen:pick});
            window.__nnH.picks.push(tagOf(cands[pick],player));
            ev.ai1=(function(w){return function(c){return c===w?100:-1}})(cands[pick]);
            ev.ai2=function(){return 1};
            ev.result='ai';
            _status.auto=true;
            window.__nnH.injs++;
          } else if(cands.length>=1){
            // 无权重时退化为规则 AI
            return ev;
          } else if(ev.forceOff===true){
            ev.ai1=function(){return -1};ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;
          }
        }catch(e){}
      }
      return ev;
    };};
    proto.chooseToUse=wrap(proto.chooseToUse);
    for(var pi=0;pi<game.players.length;pi++){var pl=game.players[pi];if(pl&&typeof pl.chooseToUse==='function'&&!pl._nnHw){pl.chooseToUse=wrap(pl.chooseToUse);pl._nnHw=true;}}
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const HLOG_FN = `(function(){try{var q=window.__nnH;if(!q)return 'null';return JSON.stringify({calls:q.calls,injs:q.injs,picks:q.picks.slice(0,60),log:q.log.slice(0,60)})}catch(e){return 'ERR'}})()`;

// ---------- 状态 ----------
let st = MODE === 'train' ? { net: null, games: [], baseline: 0 } : { games: [] };
try { if (fs.existsSync(COLLECT)) { const j = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); st.games = j.games || []; st.baseline = j.baseline || 0; } } catch(e){}
const save = () => { try { fs.writeFileSync(COLLECT, JSON.stringify({ games: st.games, baseline: st.baseline, instance: INSTANCE })); } catch(e){} };

// 初始化网络（train 模式：读共享或本地）
const net = new LSTMNet(1234 + INSTANCE);
if (MODE === 'train') {
  try { if (fs.existsSync(SHARED)) { const j = JSON.parse(fs.readFileSync(SHARED, 'utf8')); if (j.p) net.fromJSON(j.p); rec('[init] 采用共享权重'); } } catch(e){}
}
if (MODE === 'eval') {
  const model = process.env.EVAL_MODEL || 'shared';
  if (model === 'shared') {
    const j = JSON.parse(fs.readFileSync(SHARED, 'utf8'));
    net.fromJSON(j.p); rec('eval: loaded shared weights games='+String(j.games));
  } else {
    rec('[eval] 使用随机初始化权重（同 seed 快照）');
  }
}
function pushLocal() {
  try { fs.writeFileSync(`p112_w_i${INSTANCE}.json`, JSON.stringify({ p: net.toJSON(), games: st.games.length, at: Date.now() })); } catch(e){}
}

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: `p112.gym.i${INSTANCE}.log`, autoAssertHidden: false });
try {
  let warmed = false;
  for (let w = 0; w < 4 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=sw${INSTANCE}${w}&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('warm timeout')), 200000))]);
      warmed = true; rec('[warm] 成功');
    } catch (e) { rec(`[warm] 失败 ${String(e.message).slice(0,40)}`); await sleep(8000); }
  }
  for (let i = st.games.length; i < N; i++) {
    if (MODE === 'train' && i > 0 && i % SYNC_EVERY === 0) {
      try { if (fs.existsSync(SHARED)) { const j = JSON.parse(fs.readFileSync(SHARED, 'utf8')); if (j.p) { net.fromJSON(j.p); rec(`[sync] 采用共享权重 (games=${j.games})`); } } } catch(e){}
      pushLocal();
    }
    const seed = `i${INSTANCE}x${SEED_BASE + i}`;
    const row = { seed, i, started: false, done: false };
    try {
      await evlPage(SET_SEED_FN(seed));
      const obs = await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${INSTANCE}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('reset timeout 200s')), 200000))
      ]);
      row.started = true; row.me = obs.name;
    } catch (e) { row.reason = String(e.message).slice(0, 50); st.games.push(row); save(); rec(`${seed} 起局失败 ${row.reason}`); continue; }
    // 注入权重 + hook
    const flat = flatten(net);
    await evlPage(`(function(){try{window.__nnP=${JSON.stringify(flat)};return 'wok'}catch(e){return 'ERR'}})()`);
    await evlPage(makeHook(MODE !== 'eval' ? true : false));
    await evlPage(AUTO_FN);
    let over = false, lastUc = 0, lastHand = -1, lastChange = 0;
    const t0 = Date.now();
    for (let k = 0; k < 140; k++) {
      if (Date.now() - t0 > 115000) { row.reason = 'wallclock'; break; }
      await sleep(600);
      await evlPage(AUTO_FN);
      const s = await evlPage(SNAP_FN);
      if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') { row.reason = 'page-hang'; break; }
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (o.over) { over = true; break; }
      const prog = (o.uc || 0) !== lastUc || o.hand !== lastHand;
      if (prog) { lastChange = k; lastUc = o.uc || 0; lastHand = o.hand; }
      if (k - lastChange >= 40 && k > 5) { row.reason = 'freeze40s'; break; }
    }
    row.done = over;
    try { row.proof = JSON.parse(await evlPage(PROOF_FN)); } catch(e){}
    try { const q = await evlPage(HLOG_FN); row.h = (q && q !== 'null') ? JSON.parse(q) : null; } catch(e){}
    if (row.proof && row.h) {
      const norm = t => String(t).replace(/[shcdn]$/, '');
      const usedN = (row.proof.used || []).map(norm);
      const picks = row.h.picks || [];
      row.causal = { picks: picks.length, hits: picks.filter(p => usedN.indexOf(norm(p)) >= 0).length };
      row.victory = row.proof.victory; row.identity = row.proof.identity; row.meChar = row.proof.meChar;
      row.reward = (row.victory === true) ? 1 : (row.victory === false ? -1 : 0);
    }
    // 训练更新（截断 BPTT，DMC：q(chosen) → R）
    if (MODE === 'train' && row.done && row.h && row.h.log && row.h.log.length) {
      const adv = (row.reward || 0) - st.baseline;
      let lsum = 0, lcnt = 0;
      for (const d2 of row.h.log) {
        if (!d2 || !d2.stateIds) continue;
        const acts = d2.acts.map(a => Float64Array.from(a));
        const cache = net.forward(d2.stateIds, d2.histIds, acts);
        cache.cardIds = d2.cardIds;
        const loss = net.trainStep(cache, d2.chosen, (row.reward || 0), LR);
        lsum += loss; lcnt++;
      }
      row.loss = lcnt ? lsum / lcnt : null;
      st.baseline = st.baseline + ((row.reward || 0) - st.baseline) / (i + 1);
    }
    st.games.push(row); save();
    rec(`${seed} start=${row.started} done=${row.done} vic=${row.victory} me=${row.meChar} ` +
        `inj=${row.h ? row.h.injs : 0} causal=${row.causal ? row.causal.hits + '/' + row.causal.picks : '-'} ` +
        `loss=${row.loss == null ? '-' : row.loss.toFixed(4)} ${row.reason || ''}`);
  }
  if (MODE === 'train') pushLocal();
  const done = st.games.filter(g => g.done && g.victory != null);
  const won = done.filter(g => g.victory === true).length;
  const cp = st.games.map(g => g.causal).filter(Boolean);
  const picks = cp.reduce((a,c)=>a+c.picks,0), hits = cp.reduce((a,c)=>a+c.hits,0);
  const started = st.games.filter(g => g.started).length;
  const losses = st.games.map(g => g.loss).filter(x => x != null);
  rec('');
  rec('===== 汇总 =====');
  rec(`起局=${started}/${st.games.length}(${(started/Math.max(1,st.games.length)*100).toFixed(0)}%) done=${done.length} 胜=${won} 胜率=${(won/Math.max(1,done.length)).toFixed(3)}`);
  rec(`因果=${hits}/${picks}=${(hits/Math.max(1,picks)).toFixed(3)}  样本loss点=${losses.length}`);
  if (losses.length >= 4) {
    const k = Math.max(2, Math.floor(losses.length/3));
    rec(`loss 前1/3=${(losses.slice(0,k).reduce((a,b)=>a+b,0)/k).toFixed(4)} 后1/3=${(losses.slice(-k).reduce((a,b)=>a+b,0)/k).toFixed(4)}`);
  }
  st.summary = { started, att: st.games.length, done: done.length, won, picks, hits, baseline: st.baseline };
  save();
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }