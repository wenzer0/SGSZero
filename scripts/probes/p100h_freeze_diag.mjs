// p100h_freeze_diag.mjs —— 冻结现场诊断：抓 console 错误 + _status 事件栈
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100h_freeze.${RUN}.step.log`;
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };
async function evlPage(expression) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(500);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 300);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
// 事件栈 dump：当前事件名 + 父链 + finished/result + paused 状态
const DUMP_FN = `(function(){try{
  var st=typeof _status!=='undefined'?_status:null;
  if(!st) return JSON.stringify({noStatus:true});
  var chain=[], ev=st.event, n=0;
  while(ev && n<12){ chain.push({name:ev.name||'?',finished:!!ev.finished,result:(ev.result===undefined?null:typeof ev.result==='object'?'OBJ':String(ev.result).slice(0,20)),paused:!!ev.paused,step:ev._step!=null?ev._step:null}); ev=ev.parent; n++; }
  return JSON.stringify({eventName:st.event?st.event.name:'?',paused:!!st.paused,paused2:!!st.paused2,auto:!!st.auto,over:!!st.over,round:game?game.roundNumber:null,chain:chain,players:game&&game.players?game.players.map(function(p){return {n:p.name1||p.name,hp:p.hp,hand:p.countCards?p.countCards('h'):-1}}):[]});
}catch(e){return 'ERR '+e.message}})()`;
const CONSOLE_WRAP = `(function(){try{
  if(window.__nnCatch) return 'already';
  window.__nnCatch = { errs: [], logs: [] };
  var oe = window.onerror; window.onerror = function(msg, src, line, col, err){
    window.__nnCatch.errs.push(String(msg).slice(0,200));
    if (oe) return oe.apply(this, arguments); return false;
  };
  window.__nnCatch.errs.push('installed');
  return 'installed';
}catch(e){return 'ERR '+e.message}})()`;
const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100h_freeze.log', autoAssertHidden: false });
try {
  let found = 0;
  for (let t = 0; t < 6 && found < 2; t++) {
    const obs = await gym.reset();
    rec(`[freeze#${t}] me=${obs.name}`);
    await evlPage(CONSOLE_WRAP);
    // 等待对局推进或冻结
    let last = '', frozenAt = -1;
    for (let k = 0; k < 40; k++) {
      await sleep(1000);
      const s = await evlPage(DUMP_FN);
      if (k % 10 === 0) rec(`[freeze#${t} t=${k}s] ${s.slice(0, 220)}`);
      if (s !== last && s.indexOf('noStatus') < 0) { last = s; }
      if (k >= 12) {
        // 连续 12s 事件链不变 → 冻结候选
        const frozen = await evlPage(DUMP_FN);
        if (frozen === last && last.indexOf('paused2:false') >= 0 && last.indexOf('over:false') >= 0) { frozenAt = k; break; }
        last = frozen;
      }
    }
    if (frozenAt > 0 || (await evlPage(DUMP_FN)).indexOf('over:false') >= 0) {
      rec(`[freeze#${t}] 冻结/未推进候选 frozenAt=${frozenAt}`);
      const d = await evlPage(DUMP_FN);
      rec('[freeze#t] DUMP ' + d.slice(0, 1600));
      const c = await evlPage(`(function(){try{return JSON.stringify(window.__nnCatch)}catch(e){return '{}'}})()`);
      rec('[freeze#t] CONSOLE ' + c.slice(0, 1200));
      found++;
    }
  }
  rec('=== done found=' + found);
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }