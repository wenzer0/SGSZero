// P100 件2(v5)：done 终局四证 + 完整矩阵/独立判定/done统计 全部脚本落盘，N 跑满
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const STRAT = process.argv[2] || 'A';
const N = parseInt(process.argv[3] || '3', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100b_rlprobe5.${RUN}.step.log`;
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };

async function evlPage(expression) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(600);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 90);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100b_rlprobe5.log', autoAssertHidden: false });
const matrix = {};
const CARD_TYPES = ['chooseCard', 'chooseToDiscard', 'chooseToRespond'];
let summary = [];

function recStep(evn, kind, result, finished, reason, next, doneStep, progressed) {
  matrix[evn] = matrix[evn] || { n: 0, progress: 0, loop: 0, done: 0, finT: 0, finF: 0, shapes: {} };
  const m = matrix[evn]; m.n++;
  const sh = (result && result.indexOf('{') === 0) ? result.replace(/[":{}/\\[]/g, '').split(',').map(s => (s.split(':')[0] || '').trim()).filter(Boolean).slice(0, 5).join('+') : (result || 'null');
  m.shapes[sh] = (m.shapes[sh] || 0) + 1;
  if (finished === true) m.finT++; else m.finF++;
  if (doneStep) m.done++;
  if (progressed) m.progress++; else m.loop++;
}
async function readEndgameProof(idx, steps, reward) {
  // 终局四证：over 来源(st.over vs deadAll)、round、players hp、victory
  const p = await evlPage(`(function(){try{var g=window.game;var st=typeof _status!=='undefined'?_status:null;var all=st&&st.over&&g&&g.players&&g.players.every?g.players.every(function(x){return x.isDead?x.isDead():false;}):false;return JSON.stringify({stOver:st?!!st.over:false,victory:st?st.victory:null,deadAll:all,round:g&&g.roundNumber!=null?g.roundNumber:null,phase:g&&g.phaseNumber!=null?g.phaseNumber:null,hp:g&&g.players?g.players.map(function(x){return (x.hp||0)+'/'+(x.maxHp||0)}):[]})}catch(e){return 'ERR '+e.message}})()`);
  const ev = await evlPage(`(function(){try{var st=typeof _status!=='undefined'?_status:null;return st&&st.event?st.event.name:'?'}})()`);
  rec(`[game#${idx}] DONE四证 steps=${steps} reward=${reward} proof=${p} evAfter=${ev}`);
}
async function runOne(idx) {
  const obs = await gym.reset();
  rec(`[game#${idx}] me=${obs.name}`);
  let steps = 0, reward = null, doneF = false, prevEvn = null;
  for (let k = 0; k < 40; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) { if (d && d.over) { doneF = true; reward = 0; rec(`[game#${idx} step${k}] OVER-direct`); break; } await sleep(600); continue; }
    const pick = (STRAT === 'A') ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0]) : acts[Math.floor(Math.random() * acts.length)];
    const r = await gym.step(pick.id);
    const info = r.info || {};
    steps++;
    const rb = await evlPage(`(function(){try{return JSON.stringify(window.__lastInj||null)}catch(e){return 'ERR'}})()`);
    let rbO = null; try { rbO = JSON.parse(rb); } catch(e){}
    const reason = info.reason || 'ok';
    const progressed = (evn !== prevEvn) || r.done;
    recStep(evn, info.injected || '-', rbO ? rbO.result : rb, rbO ? rbO.finished : null, reason, info.nextType || '-', r.done, progressed);
    rec(`[game#${idx} step${steps}] ev=${evn} pick=${pick.kind}:${String(pick.desc).slice(0,10)} injected=${info.injected||'-'} fb=${info.fallback||'-'} reason=${reason} next=${info.nextType||'-'} done=${r.done} prog=${progressed} rb=${rb}`);
    prevEvn = evn;
    if (r.done) { doneF = true; reward = r.reward; rec(`[game#${idx} step${steps}] DONE-STEP reward=${r.reward}`); await readEndgameProof(idx, steps, r.reward); break; }
  }
  summary.push({ idx, steps, done: doneF, reward });
  rec(`[game#${idx} RESULT] steps=${steps} done=${doneF} reward=${reward}`);
}
try {
  for (let i = 0; i < N; i++) await runOne(i);
  rec('=== 全类型矩阵（脚本产物） ===');
  Object.keys(matrix).sort().forEach(t => { const m = matrix[t]; rec(`type=${t} n=${m.n} shapes=${JSON.stringify(m.shapes)} finT=${m.finT} finF=${m.finF} progress=${m.progress} loop=${m.loop} done=${m.done}`); });
  rec('=== 被修分支独立判定 ===');
  const ck = CARD_TYPES.filter(t => matrix[t]);
  if (!ck.length) rec('card-samples: NONE → 不判（无样本）');
  else { const anyProg = ck.some(t => matrix[t].progress > 0); const allLoop = ck.every(t => matrix[t].progress === 0 && matrix[t].loop > 0); rec(`card=${JSON.stringify(ck)} anyProgress=${anyProg} allSameLoop=${allLoop} 判定=${anyProg ? '有推进（弱证据，n=' + ck.reduce((s, t) => s + matrix[t].n, 0) + '）' : (allLoop ? '同事件回环' : '混合')}`); }
  const dn = summary.filter(s => s.done);
  rec('=== done 统计 ===');
  summary.forEach(s => rec(JSON.stringify(s)));
  rec('done=' + dn.length + '/' + N + ' 可用信号率=' + (N ? (dn.length / N).toFixed(2) : 'n/a'));
  if (dn.length >= 2) {
    const win = dn.filter(s => s.reward === 1).length, loss = dn.filter(s => s.reward === -1).length;
    rec(`胜负两侧 win=${win} loss=${loss} → ${(win > 0 && loss > 0) ? ('方向一致性候选=' + (Math.max(win, loss) / dn.length).toFixed(2)) : '样本不足（需胜负两侧）'}`);
  } else rec('样本不足（N 局都 done 且胜负两侧才谈方向一致性）');
} catch (e) { rec('[probe ERROR] ' + e.message); }
finally { await gym.close(); }
