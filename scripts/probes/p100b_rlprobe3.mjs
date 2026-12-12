// P100 件3：注后读回 ev.result/ev.finished/directresult（__lastInj）+ r.info，同源落盘打印
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const STRAT = process.argv[2] || 'A';
const N = parseInt(process.argv[3] || '3', 10);
const STEPLOG = 'p100b_rlprobe3.step.log';
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };

async function evlPage(expression) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(1000);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 100);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100b_rlprobe3.log', autoAssertHidden: false });
let summary = [];
async function runOne(idx) {
  const obs = await gym.reset();
  rec(`[game#${idx}] me=${obs.name}`);
  let steps = 0, reward = null, doneF = false;
  for (let k = 0; k < 200; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) { if (d && d.over) { rec(`[game#${idx} step${k}] OVER`); doneF = true; break; } await sleep(700); continue; }
    const pick = (STRAT === 'A') ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0]) : acts[Math.floor(Math.random() * acts.length)];
    const r = await gym.step(pick.id);
    const info = r.info || {};
    steps++;
    const readback = await evlPage(`(function(){try{return JSON.stringify(window.__lastInj||null)}catch(e){return 'ERR'}})()`);
    const line = `[game#${idx} step${steps}] ev=${evn} pick=${pick.kind}:${String(pick.desc).slice(0,12)} injected=${info.injected||'-'} fb=${info.fallback||'-'} next=${info.nextType||'-'} done=${r.done} readback=${readback}`;
    rec(line);
    if (r.done) { reward = r.reward; doneF = true; rec(`[game#${idx} step${steps}] DONE reward=${r.reward}`); break; }
  }
  summary.push({ idx, steps, done: doneF, reward });
  rec(`[game#${idx} RESULT] steps=${steps} done=${doneF} reward=${reward}`);
}
try {
  for (let i = 0; i < N; i++) await runOne(i);
  const dn = summary.filter(s => s.done);
  rec('=== P100件3 判定 ===');
  summary.forEach(s => rec(JSON.stringify(s)));
  rec('done样本=' + dn.length + '/' + N + ' 可用信号率=' + (N ? (dn.length / N).toFixed(2) : 'n/a'));
  if (dn.length) rec('方向一致性(胜/终局)=' + (dn.filter(s => s.reward === 1).length / dn.length).toFixed(2));
} catch (e) { rec('[probe ERROR] ' + e.message); }
finally { await gym.close(); }
