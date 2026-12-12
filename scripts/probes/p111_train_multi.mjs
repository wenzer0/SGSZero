// p111_train_multi.mjs —— 多实例并行：门禁(gate) + 训练(train)
// 门禁：3 实例各 10 局，确认 Q1 hook 与 seed 注入各自独立、不串号（分文件落盘）
// 训练：N 局/实例，共享 w（shared_w.json，每 5 局同步一次），7 维 φ + DMC ±1 + 对抗规则 AI
// 落盘：loss 曲线、w 轨迹、因果命中、起局成功率
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const INSTANCE = parseInt(process.env.INSTANCE_ID || '1', 10);
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N = parseInt(process.env.N_GAMES || '10', 10);
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const MODE = process.env.MODE || 'gate';
const LR = parseFloat(process.env.LR || '0.05');
const TEMP = parseFloat(process.env.TEMP || '1.0');
const SYNC_EVERY = parseInt(process.env.SYNC_EVERY || '5', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const LOG = `p111_${MODE}_i${INSTANCE}.log`;
const COLLECT = MODE === 'gate' ? `p111_gate_i${INSTANCE}.json` : `p111_train_i${INSTANCE}.json`;
const SHARED_W = 'p111_shared_w.json';
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(`[i${INSTANCE}] ` + l); };

async function evlPage(expression) {
  let list;
  try {
    const ac = new AbortController(); const t = setTimeout(() => ac.abort(), 6000);
    const resp = await fetch('http://127.0.0.1:' + CDP_PORT + '/json', { signal: ac.signal });
    clearTimeout(t); list = await resp.json();
  } catch (e) { return 'EVL-TIMEOUT'; }
  const page = list.find(tm => tm.type === 'page' && tm.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  try { await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); }); } catch (e) { return 'EVL-TIMEOUT'; }
  await sleep(450);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await Promise.race([send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 5000))]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 160);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'ok'}catch(e){return 'ERR'}})()`;
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zA=g.zhu.isAlive();v=(g.me===g.zhu)?zA:!zA;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,over:over,victory:v})}catch(e){return 'ERR'}})()`;
const PROOF_FN = `(function(){try{
  var g=window.game, st=typeof _status!=='undefined'?_status:null;
  var over=st?!!st.over:false; var victory=null;
  if(over&&g&&g.zhu&&g.me){ try{ var zA=g.zhu.isAlive(); victory=(g.me===g.zhu)?zA:!zA; }catch(e){} }
  var used=[];
  if(g&&g.me&&g.me.actionHistory){ for(var i=0;i<g.me.actionHistory.length;i++){ var b=g.me.actionHistory[i]; if(b&&b.useCard) for(var j=0;j<b.useCard.length;j++){ var e=b.useCard[j]; var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null); used.push(cc?(String(cc.name)+(cc.number!=null?cc.number:'')):'?'); } } }
  return JSON.stringify({stOver:over, victory:victory, identity:(g&&g.me)?g.me.identity:null,
    meChar:(g&&g.me)?(g.me.name1||g.me.name):null, used:used.slice(0,60),
    alive:(g&&g.players)?g.players.filter(function(x){return x.alive;}).length:-1,
    round:(g&&g.roundNumber!=null)?g.roundNumber:null})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
function makeQ1Hook(wArr, temp, explore) {
  return `(function(){try{
    if(window.__nnQ1){ window.__nnW=${JSON.stringify(wArr)}; window.__nnTemp=${temp}; window.__nnExpl=${explore}; return 'updated'; }
    window.__nnQ1={calls:0,injs:0,picks:[],log:[]};
    window.__nnW=${JSON.stringify(wArr)}; window.__nnTemp=${temp}; window.__nnExpl=${explore};
    var proto=lib.element.player;
    var ATK=['nanman','wanjian','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo','zhuman','qice','jieying'];
    var DEF=['shan','tao','wuxie'];
    var EQ=['zhangba','qilin','guanshi','fangtian','qinglong','qinggang','chitu','dilu','zhuahuang','hanbing','cixiong','guding','renwang','tengjia','baiyin','jueying','muniu','zhuge','bagua'];
    function nm(c,p){try{return String(lib.get.name(c,p))}catch(e){return ''}}
    function num(c,p){try{var n=lib.get.number(c,p);return (n==null)?5:n}catch(e){return 5}}
    function tagOf(c,p){try{var N=lib.get.name(c,p),n=lib.get.number(c,p),su=lib.get.suit(c,p);var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';return String(N)+(n==null?'x':n)+s}catch(e){return '?'}}
    function phi(c,p){var N=nm(c,p);var isSha=N==='sha'?1:0,isAtk=ATK.indexOf(N)>=0?1:0,isDef=DEF.indexOf(N)>=0?1:0,isEq=EQ.indexOf(N)>=0?1:0;var isOther=(!isSha&&!isAtk&&!isDef&&!isEq)?1:0;return [1,isSha,isAtk,isDef,isEq,isOther,num(c,p)/13];}
    var s=${987654321 + INSTANCE * 7919}; function rnd(){s=(s*1664525+1013904223)>>>0;return s/4294967296;}
    var wrap=function(orig){return function(){
      var player=this,args=Array.prototype.slice.call(arguments);
      var ev=orig.apply(this,args);
      window.__nnQ1.calls++;
      if(player===game.me&&ev&&ev.filterCard){
        try{
          var hs=player.getCards('h'),cands=[];
          for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i])}catch(e){}}
          if(cands.length>=1){
            var W=window.__nnW||[],T=window.__nnTemp||1,phis=[],sc=[],mx=-1e9;
            for(var j=0;j<cands.length;j++){var ph=phi(cands[j],player);phis.push(ph);var v=0;for(var d=0;d<ph.length;d++)v+=(W[d]||0)*ph[d];sc.push(v);if(v>mx)mx=v;}
            var ex=[],sum=0;for(var j2=0;j2<sc.length;j2++){var e=Math.exp((sc[j2]-mx)/T);ex.push(e);sum+=e;}
            var probs=ex.map(function(e){return e/sum});var pick=0;
            if(window.__nnExpl){var u=rnd(),acc=0;for(var j3=0;j3<probs.length;j3++){acc+=probs[j3];if(u<=acc){pick=j3;break;}}}
            else{var bi=0;for(var j4=1;j4<sc.length;j4++){if(sc[j4]>sc[bi])bi=j4;}pick=bi;}
            var meanPhi=[];for(var d2=0;d2<7;d2++){var m=0;for(var j5=0;j5<phis.length;j5++)m+=probs[j5]*phis[j5][d2];meanPhi.push(m);}
            var ent=0;for(var j6=0;j6<probs.length;j6++){if(probs[j6]>1e-12)ent-=probs[j6]*Math.log(probs[j6]);}
            window.__nnQ1.log.push({pick:phis[pick],mean:meanPhi,lp:Math.log(probs[pick]+1e-12),ent:ent,n:cands.length});
            window.__nnQ1.picks.push(tagOf(cands[pick],player));
            ev.ai1=(function(w){return function(c){return c===w?100:-1}})(cands[pick]);
            ev.ai2=function(){return 1};
            ev.result='ai';
            _status.auto=true;
            window.__nnQ1.injs++;
          } else if(ev.forceOff===true){
            ev.ai1=function(){return -1};ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;
          }
        }catch(e){}
      }
      return ev;
    };};
    proto.chooseToUse=wrap(proto.chooseToUse);
    for(var pi=0;pi<game.players.length;pi++){var pl=game.players[pi];if(pl&&typeof pl.chooseToUse==='function'&&!pl._nnQ1w){pl.chooseToUse=wrap(pl.chooseToUse);pl._nnQ1w=true;}}
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const Q1_LOG_FN = `(function(){try{var q=window.__nnQ1;if(!q)return 'null';return JSON.stringify({calls:q.calls,injs:q.injs,picks:q.picks.slice(0,60),log:q.log.slice(0,200)})}catch(e){return 'ERR'}})()`;

let st = { w: [0,0,0,0,0,0,0], baseline: 0, games: [], instance: INSTANCE };
try { if (fs.existsSync(COLLECT)) st = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); } catch(e){}
const save = () => { try { fs.writeFileSync(COLLECT, JSON.stringify(st)); } catch(e){} };
function readSharedW() {
  try {
    if (!fs.existsSync(SHARED_W)) return null;
    const j = JSON.parse(fs.readFileSync(SHARED_W, 'utf8'));
    return Array.isArray(j.w) ? j : null;
  } catch(e) { return null; }
}
function writeLocalW() {
  try { fs.writeFileSync(`p111_w_i${INSTANCE}.json`, JSON.stringify({ w: st.w, games: st.games.length, baseline: st.baseline, instance: INSTANCE, at: Date.now() })); } catch(e){}
}

async function playOne(gym, seed, wArr, explore) {
  const row = { seed, started: false, reason: null, done: false };
  try {
    await evlPage(SET_SEED_FN(seed));
    const obs = await Promise.race([
      gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${INSTANCE}` }),
      new Promise((r, j) => setTimeout(() => j(new Error('reset timeout 200s')), 200000))
    ]);
    row.started = true; row.me = obs.name;
  } catch (e) { row.reason = String(e.message).slice(0, 50); return row; }
  await evlPage(makeQ1Hook(wArr, TEMP, explore));
  await evlPage(AUTO_FN);
  let over = false, lastUc = 0, lastHand = -1, lastChange = 0;
  const t0 = Date.now();
  for (let k = 0; k < 140; k++) {
    if (Date.now() - t0 > 110000) { row.reason = 'wallclock110s'; break; }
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
  try { row.proof = JSON.parse(await evlPage(PROOF_FN)); } catch(e) {}
  try { const q = await evlPage(Q1_LOG_FN); row.q1 = (q && q !== 'null') ? JSON.parse(q) : null; } catch(e) {}
  if (row.proof && row.q1) {
    const norm = t => String(t).replace(/[shcdn]$/, '');
    const usedN = (row.proof.used || []).map(norm);
    const picks = row.q1.picks || [];
    row.causal = { picks: picks.length, hits: picks.filter(p => usedN.indexOf(norm(p)) >= 0).length };
    row.victory = row.proof.victory; row.identity = row.proof.identity;
    row.meChar = row.proof.meChar;
    row.reward = (row.victory === true) ? 1 : (row.victory === false ? -1 : 0);
  }
  return row;
}

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: `p111.gym.i${INSTANCE}.log`, autoAssertHidden: false });
try {
  let warmed = false;
  for (let w = 0; w < 4 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=gw${INSTANCE}${w}&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('warm timeout')), 200000))]);
      warmed = true; rec('[warm] 成功');
    } catch (e) { rec(`[warm] 失败 ${String(e.message).slice(0,40)}`); await sleep(8000); }
  }
  for (let i = st.games.length; i < N; i++) {
    // 训练模式：每 SYNC_EVERY 局读共享 w
    if (MODE === 'train' && i > 0 && i % SYNC_EVERY === 0) {
      const sh = readSharedW();
      if (sh) { st.w = sh.w; rec(`[sync] 采用共享 w=[${st.w.map(x=>x.toFixed(3)).join(',')}] (from i${sh.by})`); }
      writeLocalW();
    }
    const seed = `i${INSTANCE}s${SEED_BASE + i}`;
    const row = await playOne(gym, seed, st.w, MODE === 'train');
    row.i = i;
    let lossVal = null;
    if (MODE === 'train' && row.done && row.q1 && row.q1.log && row.q1.log.length) {
      const adv = (row.reward || 0) - st.baseline;
      let lsum = 0, lcnt = 0;
      for (const s2 of row.q1.log) {
        if (!s2 || !s2.pick || !s2.mean) continue;
        for (let d = 0; d < 7; d++) st.w[d] += LR * adv * ((s2.pick[d] || 0) - (s2.mean[d] || 0));
        lsum += -s2.lp; lcnt++;
      }
      lossVal = lcnt ? lsum / lcnt : null;
      st.baseline = st.baseline + ((row.reward || 0) - st.baseline) / (i + 1);
    }
    row.loss = lossVal;
    row.w = st.w.map(x => Math.round(x * 1000) / 1000);
    st.games.push(row); save();
    rec(`${seed} start=${row.started} done=${row.done} vic=${row.victory} me=${row.meChar} id=${row.identity} ` +
        `inj=${row.q1 ? row.q1.injs : 0} causal=${row.causal ? row.causal.hits + '/' + row.causal.picks : '-'} ` +
        `loss=${lossVal == null ? '-' : lossVal.toFixed(4)} w=[${st.w.map(x=>x.toFixed(2)).join(',')}] ${row.reason || ''}`);
  }
  writeLocalW();
  // 汇总
  const done = st.games.filter(g => g.done && g.victory != null);
  const won = done.filter(g => g.victory === true).length;
  const cp = st.games.map(g => g.causal).filter(Boolean);
  const picks = cp.reduce((a,c)=>a+c.picks,0), hits = cp.reduce((a,c)=>a+c.hits,0);
  const att = st.games.length, started = st.games.filter(g => g.started).length;
  const losses = st.games.map(g => g.loss).filter(x => x != null);
  rec('');
  rec('===== 汇总 =====');
  rec(`起局=${started}/${att}(${(started/Math.max(1,att)*100).toFixed(0)}%) done=${done.length} 胜=${won} 胜率=${(won/Math.max(1,done.length)).toFixed(3)}`);
  rec(`因果=${hits}/${picks}=${(hits/Math.max(1,picks)).toFixed(3)}`);
  rec(`w=[${st.w.map(x=>x.toFixed(3)).join(',')}] baseline=${st.baseline.toFixed(3)}`);
  if (losses.length) {
    const k = Math.max(2, Math.floor(losses.length/3));
    rec(`loss 前1/3=${(losses.slice(0,k).reduce((a,b)=>a+b,0)/k).toFixed(4)} 后1/3=${(losses.slice(-k).reduce((a,b)=>a+b,0)/k).toFixed(4)} n=${losses.length}`);
  }
  st.summary = { started, att, done: done.length, won, picks, hits, w: st.w, baseline: st.baseline };
  save();
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }