// p115_victory_verify.mjs —— victory 口径独立自证（不注入策略，me 走引擎规则 AI）
// 只 hook game.over 记录 overArg（win/lose/平局），并落盘 me.identity，用于 win/lose 两侧证据
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N = parseInt(process.env.N || '15', 10);
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const TAG = process.env.TAG || 'v1';
const LOG = `p115_${TAG}.log`;
const COLLECT = `p115_${TAG}.json`;
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(l); };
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
const HOOK_OVER_FN = `(function(){try{
  window.__nnV={overArg:null,overRaw:null,calls:0,identity:null};
  if(!game.__nnOverHook2){
    var _o=game.over;
    game.over=function(arg){
      try{ window.__nnV.calls++; window.__nnV.overRaw=String(arg);
        window.__nnV.overArg=(arg===true)?'win':((arg===false)?'lose':String(arg));
        window.__nnV.identity=(game.me&&game.me.identity)?game.me.identity:null;
      }catch(e){}
      return _o.apply(this,arguments);
    };
    game.__nnOverHook2=true;
  }
  return 'overHooked';
}catch(e){return 'EXC '+e.message}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
const SNAP_FN = `(function(){try{var st=typeof _status!=='undefined'?_status:null;var g=window.game;var n=0;if(g&&g.me&&Array.isArray(g.me.actionHistory)){for(var i=0;i<g.me.actionHistory.length;i++){var b=g.me.actionHistory[i];if(b&&b.useCard)n+=b.useCard.length;}}return JSON.stringify({over:st?!!st.over:false,uc:n,round:g&&g.roundNumber})}catch(e){return 'ERR'}})()`;
const PROOF_FN = `(function(){try{
  var g=window.game, st=typeof _status!=='undefined'?_status:null;
  var v=window.__nnV||{};
  var me=(g&&g.me)?{name:(g&&g.me.name1||g.me.name),identity:g.me.identity,alive:g.me.alive,hp:g.me.hp}:null;
  var rounds={};
  if(g&&g.players){for(var i=0;i<g.players.length;i++){var id=g.players[i].identity||'?';rounds[id]=(rounds[id]||0)+1;}}
  return JSON.stringify({stOver:st?!!st.over:false, overArg:v.overArg, overRaw:v.overRaw, overCalls:v.calls,
    me:me, identityCounts:rounds, zhuAlive:(g&&g.zhu)?g.zhu.isAlive():null,
    aliveCount:(g&&g.players)?g.players.filter(function(x){return x.alive;}).length:-1,
    round:(g&&g.roundNumber!=null)?g.roundNumber:null})}catch(e){return 'ERR '+e.message}})()`;

let out={results:[]};
try{ if(fs.existsSync(COLLECT)) out=JSON.parse(fs.readFileSync(COLLECT,'utf8')); }catch(e){}
const save=()=>{ try{ fs.writeFileSync(COLLECT, JSON.stringify(out)); }catch(e){} };
const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: `p115_${TAG}.gym.log`, autoAssertHidden: false, mode: 'identity' });
try {
  let warmed=false;
  for(let w=0;w<5&&!warmed;w++){
    try{ await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`); await sleep(12000);
      await Promise.race([gym.reset({url:`http://127.0.0.1:8089/index.html?seed=vw${TAG}${w}&v=${Date.now()}`}),
        new Promise((r,j)=>setTimeout(()=>j(new Error('warm timeout')),220000))]);
      warmed=true; rec('[warm] 成功');
    }catch(e){ rec(`[warm] 失败 ${String(e.message).slice(0,40)}`); await sleep(8000); }
  }
  for(let i=out.results.length;i<N;i++){
    const seed=`${TAG}s${SEED_BASE+i}`;
    const row={seed,i,started:false,done:false,reason:null};
    try{
      await evlPage(SET_SEED_FN(seed));
      const obs=await Promise.race([
        gym.reset({url:`http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}`}),
        new Promise((r,j)=>setTimeout(()=>j(new Error('reset timeout 220s')),220000))]);
      row.started=true; row.me=obs.name;
    }catch(e){ row.reason=String(e.message).slice(0,50); out.results.push(row); save(); rec(`${seed} 起局失败`); continue; }
    await evlPage(HOOK_OVER_FN);
    await evlPage(AUTO_FN);
    let over=false,lastUc=0,lastChange=0;
    const t0=Date.now();
    for(let k=0;k<300;k++){
      if(Date.now()-t0>200000){ row.reason='wallclock'; break; }
      await sleep(700); await evlPage(AUTO_FN);
      const s=await evlPage(SNAP_FN);
      if(s==='EVL-TIMEOUT'||s==='NO-PAGE'){ row.reason='page-hang'; break; }
      let o={}; try{o=JSON.parse(s);}catch(e){}
      if(o.over){ over=true; break; }
      if((o.uc||0)!==lastUc){ lastChange=k; lastUc=o.uc||0; }
      if(k-lastChange>=70&&k>10){ row.reason='freeze'; break; }
    }
    row.done=over;
    try{ row.proof=JSON.parse(await evlPage(PROOF_FN)); }catch(e){}
    if(row.proof){
      row.overArg=row.proof.overArg; row.overRaw=row.proof.overRaw;
      row.identity=row.proof.me?row.proof.me.identity:null;
      row.victory=(row.overArg==='win')?true:((row.overArg==='lose')?false:null);
      row.identityCounts=row.proof.identityCounts; row.zhuAlive=row.proof.zhuAlive;
      row.aliveCount=row.proof.aliveCount; row.round=row.proof.round;
    }
    out.results.push(row); save();
    rec(`${seed} done=${row.done} id=${row.identity} overArg=${row.overArg} raw=${row.overRaw} ` +
        `round=${row.round} zhuAlive=${row.zhuAlive} alive=${row.aliveCount} ${row.reason||''}`);
  }
  const dn=out.results.filter(r=>r.done&&r.overArg!=null);
  const wins=dn.filter(r=>r.overArg==='win').length;
  const loses=dn.filter(r=>r.overArg==='lose').length;
  const others=dn.filter(r=>r.overArg!=='win'&&r.overArg!=='lose').length;
  rec('');
  rec('===== victory 自证汇总 =====');
  rec(`起局 ${out.results.filter(r=>r.started).length}/${out.results.length}；终局有 overArg ${dn.length}`);
  rec(`overArg=win ${wins} / lose ${loses} / 其他 ${others}`);
  rec(`identity×overArg: ${JSON.stringify(dn.map(r=>[r.identity,r.overArg]))}`);
  out.summary={started:out.results.filter(r=>r.started).length,att:out.results.length,withArg:dn.length,wins,loses,others};
  save();
  rec('saved '+COLLECT);
}catch(e){ rec('[ERROR] '+e.message); }
finally{ await gym.close(); }
