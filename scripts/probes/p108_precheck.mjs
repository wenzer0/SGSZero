// p108_precheck.mjs —— P108 前置档：真引擎稳定起局 + Q1 创建时 hook 完整局 + 终局四证 + 因果臂复验
// 判据（用户件2）：N>=8/10 稳定起局 + 完整局 done + 因果命中>=0.8 → 进训练档
// 失败（players=0 / getFileList fs 异常 / 起局不稳）→ 上报阻断，不逐项修起局
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N = parseInt(process.env.N || '10', 10);
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const LOG = `p108_precheck.${RUN}.log`;
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(l); };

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
// 终局四证 + 牌级因果证据
const PROOF_FN = `(function(){try{
  var g=window.game, st=typeof _status!=='undefined'?_status:null;
  var alive=(g&&g.players)?g.players.filter(function(x){return x.alive;}).length:-1;
  var hp=(g&&g.players)?g.players.map(function(x){return x.name+':'+x.hp+'/'+x.maxHp;}):[];
  var used=[];
  if(g&&g.me&&g.me.actionHistory){ for(var i=0;i<g.me.actionHistory.length;i++){ var b=g.me.actionHistory[i]; if(b&&b.useCard) for(var j=0;j<b.useCard.length;j++){ var e=b.useCard[j]; var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null); used.push(cc?(String(cc.name)+(cc.number!=null?cc.number:'')):'?'); } } }
  return JSON.stringify({stOver: st?!!st.over:null, deadAll: alive===0, alive: alive,
    round: g&&g.roundNumber!=null?g.roundNumber:null, hp: hp, used: used.slice(0,40),
    players: g&&g.players?g.players.length:-1,
    me: g&&g.me?(g.me.name1||g.me.name):null})}catch(e){return 'ERR '+e.message}})()`;
// Q1 创建时 hook：对 me 的 chooseToUse 注入指定牌 X（写 ai1/ai2/result='ai'）
function makeInjectHook(forceTag) {
  return `(function(){try{
    if(window.__nnQ1) return 'already';
    window.__nnQ1={calls:0,injs:0,picks:[]};
    var proto=lib.element.player;
    var want=${JSON.stringify(forceTag)};
    function tagOf(c,p){try{var nm=lib.get.name(c,p),num=lib.get.number(c,p),su=lib.get.suit(c,p);var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';return String(nm)+(num===null?'x':num)+s;}catch(e){return '?';}}
    var wrap=function(orig){return function(){
      var player=this, args=Array.prototype.slice.call(arguments);
      var ev=orig.apply(this,args);
      window.__nnQ1.calls++;
      if(player===game.me&&ev&&ev.filterCard){
        try{
          var hs=player.getCards('h'), cands=[];
          for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i]);}catch(e){}}
          if(cands.length>=1){
            var pick=null;
            if(want){ for(var j=0;j<cands.length;j++){ if(tagOf(cands[j],player)===want){ pick=cands[j]; break; } } }
            if(!pick) pick=cands[0];
            window.__nnQ1.picks.push(tagOf(pick,player));
            ev.ai1=(function(w){return function(c){return c===w?100:-1;};})(pick);
            ev.ai2=function(){return 1;};
            ev.result='ai';
            _status.auto=true;
            window.__nnQ1.injs++;
          } else if(ev.forceOff===true){
            ev.ai1=function(){return -1;}; ev.ai2=function(){return 1;}; ev.result='ai'; _status.auto=true;
          }
        }catch(e){}
      }
      return ev;
    };};
    proto.chooseToUse=wrap(proto.chooseToUse);
    for(var pi=0;pi<game.players.length;pi++){var pl=game.players[pi]; if(pl&&typeof pl.chooseToUse==='function'&&!pl._nnQ1w){pl.chooseToUse=wrap(pl.chooseToUse);pl._nnQ1w=true;}}
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'seed:'+localStorage.getItem('__nn_seed_override')}catch(e){return 'ERR'}})()`;
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zA=g.zhu.isAlive();v=(g.me===g.zhu)?zA:!zA;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:over,victory:v})}catch(e){return 'ERR'}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p108_precheck.gym.log', autoAssertHidden: false });
const results = [];
try {
  // 预热
  let warmed = false;
  for (let w = 0; w < 4 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=w${w}&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('warm timeout')), 200000))]);
      warmed = true; rec(`[warm] 成功`);
    } catch (e) { rec(`[warm] 失败 ${String(e.message).slice(0, 40)}`); await sleep(8000); }
  }

  for (let i = 0; i < N; i++) {
    const seed = 'p' + (SEED_BASE + i);
    const row = { i, seed, started: false, reason: null, done: false, proof: null, causal: null, injects: 0 };
    try {
      await evlPage(SET_SEED_FN(seed));
      const obs = await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${i}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('reset timeout 200s')), 200000))
      ]);
      row.started = true; row.me = obs.name;
      rec(`[${seed}] 起局OK me=${obs.name}`);
    } catch (e) {
      row.reason = String(e.message).slice(0, 60);
      rec(`[${seed}] 起局失败: ${row.reason}`);
      results.push(row); continue;
    }
    // 装 Q1 hook + 驱动整局
    const tag = 'sha' + (Math.floor(Math.random() * 13) + 1);
    const hr = await evlPage(makeInjectHook(null));
    await evlPage(AUTO_FN);
    let over = false; let lastUc = 0, lastHand = -1, lastChange = 0;
    const t0 = Date.now();
    for (let k = 0; k < 140; k++) {
      if (Date.now() - t0 > 110000) { rec(`[${seed}] 墙钟110s 判弃`); break; }
      await sleep(600);
      await evlPage(AUTO_FN);
      const s = await evlPage(SNAP_FN);
      if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') { rec(`[${seed}] 页面挂死`); break; }
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (o.over) { over = true; break; }
      const prog = (o.uc || 0) !== lastUc || o.hand !== lastHand;
      if (prog) { lastChange = k; lastUc = o.uc || 0; lastHand = o.hand; }
      if (k - lastChange >= 40 && k > 5) { rec(`[${seed}] 冻结40s`); break; }
    }
    row.done = over;
    const pr = await evlPage(PROOF_FN);
    try { row.proof = JSON.parse(pr); } catch(e) { row.proof = pr; }
    const q1 = await evlPage(`(function(){try{var q=window.__nnQ1;return JSON.stringify({calls:q?q.calls:0,injs:q?q.injs:0,picks:q?q.picks.slice(0,20):[]})}catch(e){return 'ERR'}})()`);
    try { const q = JSON.parse(q1); row.injects = q.injs; row.q1 = q; } catch(e) {}
    const picks = (row.q1 && row.q1.picks) ? row.q1.picks : [];
    const usedArr = (row.proof && row.proof.used) ? row.proof.used : [];
    const norm = t => String(t).replace(/[shcdn]$/, '');
    const usedN = usedArr.map(norm);
    const hit = picks.filter(p => usedN.indexOf(norm(p)) >= 0).length;
    row.causal = { picks: picks.length, hits: hit, examples: picks.slice(0, 5).concat(usedArr.slice(0, 5)) };
    rec(`[${seed}] done=${row.done} inj=${row.injects} 因果 picks=${picks.length} hits=${hit} used=${JSON.stringify(usedArr.slice(0,6))}`);
    results.push(row);
  }
  // 汇总
  const started = results.filter(r => r.started).length;
  const done = results.filter(r => r.done).length;
  rec('');
  rec('===== P108 前置档汇总 =====');
  rec(`起局成功: ${started}/${results.length}`);
  rec(`完整局 done: ${done}/${results.length}`);
  const reasons = {};
  for (const r of results) if (r.reason) { const k = r.reason.slice(0, 30); reasons[k] = (reasons[k] || 0) + 1; }
  if (Object.keys(reasons).length) rec('失败原因: ' + JSON.stringify(reasons));
  const inj = results.map(r => r.injects).filter(x => x != null);
  rec(`注入计数: ${inj.length ? Math.round(inj.reduce((a,b)=>a+b,0)/inj.length*10)/10 : 0} 次/局`);
  const cp = results.map(r=>r.causal).filter(Boolean);
  const totP = cp.reduce((a,c)=>a+c.picks,0), totH = cp.reduce((a,c)=>a+c.hits,0);
  rec(`因果命中: ${totH}/${totP} = ${totP? (totH/totP).toFixed(3):'n/a'}`);
  fs.writeFileSync('p108_precheck.json', JSON.stringify({ results, started, done, N }, null, 1));
  rec('saved p108_precheck.json');
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }