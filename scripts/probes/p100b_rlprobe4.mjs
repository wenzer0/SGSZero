// P100 件3：全类型矩阵 + 被修分支(chooseCard系)独立判定 + reason 逐落 + 日志不覆盖
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const STRAT = process.argv[2] || 'A';
const N = parseInt(process.argv[3] || '3', 10);
const RUN = new Date().toISOString().replace(/[:.]/g,'').slice(8,14); // 只 date 部分防覆盖
const STEPLOG = `p100b_rlprobe4.r${RUN}.step.log`;
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };

async function evlPage(expression) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(700);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 90);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100b_rlprobe4.log', autoAssertHidden: false });
const matrix = {};   // 类型 → {n, kinds:{}, resultShapes:{}, finishedAfter:{}, progressed, sameLoop, done}
let summary = [];
const CARD_TYPES = ['chooseCard', 'chooseToDiscard', 'chooseToRespond'];

function recordStep(evn, kind, result, finished, reason, next, doneStep, progressedFlag) {
  matrix[evn] = matrix[evn] || { n: 0, kinds: {}, shapes: {}, finT: { t: 0, f: 0 }, progressed: 0, sameLoop: 0, done: 0 };
  const m = matrix[evn];
  m.n++; m.kinds[kind] = (m.kinds[kind] || 0) + 1;
  const shape = (result && result.indexOf('{') === 0) ? result.replace(/[":{}]/g, '').split(',').map(s=>s.split(':')[0]||'').filter(Boolean).slice(0,4).join('+') : (result || 'null');
  m.shapes[shape] = (m.shapes[shape] || 0) + 1;
  if (finished === true) m.finT.t++; else m.finT.f++;
  if (doneStep) m.done++;
  if (progressedFlag) m.progressed++;
  else m.sameLoop++;
  return m.n;
}

async function runOne(idx) {
  const obs = await gym.reset();
  rec(`[game#${idx}] me=${obs.name}`);
  let steps = 0, reward = null, doneF = false, prevEvn = null;
  for (let k = 0; k < 150; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) { if (d && d.over) { rec(`[game#${idx} step${k}] OVER`); doneF = true; break; } await sleep(700); continue; }
    const pick = (STRAT === 'A') ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0]) : acts[Math.floor(Math.random() * acts.length)];
    const r = await gym.step(pick.id);
    const info = r.info || {};
    steps++;
    const rb = await evlPage(`(function(){try{return JSON.stringify(window.__lastInj||null)}catch(e){return 'ERR'}})()`);
    let rbO = null; try { rbO = JSON.parse(rb); } catch(e){}
    const reason = info.reason || 'ok';
    const progressedFlag = (evn !== prevEvn) || r.done;   // 事件变化 or done = 推进
    const n = recordStep(evn, info.injected || '-', rbO ? rbO.result : rb, rbO ? rbO.finished : null, reason, info.nextType || '-', r.done, progressedFlag);
    const line = `[game#${idx} step${steps}#${n}] ev=${evn} pick=${pick.kind}:${String(pick.desc).slice(0,10)} injected=${info.injected||'-'} fb=${info.fallback||'-'} reason=${reason} next=${info.nextType||'-'} done=${r.done} prog=${progressedFlag} rb=${rb}`;
    rec(line);
    prevEvn = evn;
    if (r.done) { reward = r.reward; doneF = true; rec(`[game#${idx} step${steps}] DONE reward=${r.reward}`); break; }
  }
  summary.push({ idx, steps, done: doneF, reward });
  rec(`[game#${idx} RESULT] steps=${steps} done=${doneF} reward=${reward}`);
}

try {
  for (let i = 0; i < N; i++) await runOne(i);
  rec('=== P100件3 全类型矩阵 ===');
  Object.keys(matrix).sort().forEach(t => { const m = matrix[t]; rec(`type=${t} n=${m.n} shapes=${JSON.stringify(m.shapes)} finT=true:${m.finT.t}/false:${m.finT.f} progressed=${m.progressed} sameLoop=${m.sameLoop} done=${m.done}`); });
  rec('=== 被修分支(chooseCard/chooseToDiscard/chooseToRespond)独立判定 ===');
  const cardKeys = CARD_TYPES.filter(t => matrix[t]);
  if (!cardKeys.length) rec('card-samples: NONE（本轮未命中被修分支）→ 不判成败（按裁定无样本不判）');
  else {
    let allLoop = true, anyProg = false;
    for (const t of cardKeys) { const m = matrix[t]; if (m.progressed > 0) anyProg = true; if (m.sameLoop > 0 && m.progressed === 0) {} else allLoop = allLoop && m.sameLoop === 0; }
    rec(`card types=${JSON.stringify(cardKeys)} anyProgress=${anyProg} allSameLoop=${cardKeys.every(t => matrix[t].progressed === 0 && matrix[t].sameLoop > 0)}`);
    rec(`判定：${anyProg ? '被修分支存在推进（判据成立方向）' : (cardKeys.every(t => matrix[t].progressed === 0) ? '被修分支全为同事件回环（判据不成立）' : '样本不足')}`);
  }
  const dn = summary.filter(s => s.done);
  rec('done样本=' + dn.length + '/' + N + ' 可用信号率=' + (N ? (dn.length / N).toFixed(2) : 'n/a'));
  if (dn.length) rec('方向一致性(胜/终局)=' + (dn.filter(s => s.reward === 1).length / dn.length).toFixed(2));
} catch (e) { rec('[probe ERROR] ' + e.message); }
finally { await gym.close(); }
