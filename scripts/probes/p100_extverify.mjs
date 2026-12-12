import fs from 'node:fs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const out = l => { console.log(l); };
const list = await (await fetch('http://127.0.0.1:9250/json')).json();
const page = list.find(t => t.type === 'page' && (t.url === '' || t.url === 'about:blank'));
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
await sleep(2500);
const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
const evl = async (e) => { for (let k = 0; k < 5; k++) { try { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 120); return r.result && r.result.result ? r.result.result.value : 'EMPTY'; } catch (err) { await sleep(600); } } return 'FAIL'; };
await send('Runtime.enable').catch(() => {});
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html?nobot=1' }).catch(() => {});
let ready = false, readyS = '';
for (let i = 0; i < 40; i++) { await sleep(1500); const s = await evl('JSON.stringify({d:(function(){try{return window.__nn_lib?__nn_lib.config.dev:\'?\'}catch(e){return \'ERR\'}})()})'); let o = {}; try { o = JSON.parse(s); } catch(e){} if (o.d === true) { ready = true; readyS = s; break; } }
out('ready: ' + ready + ' ' + readyS);
// 观察 75s：URL 稳定 + 无 reload（全局标志不重置）
let reloads = 0, lastUrl = null, changes = 0;
const t0 = Date.now();
let lastLib = 'x';
for (let i = 0; i < 15; i++) {
  await sleep(5000);
  const s = await evl(`(function(){try{return JSON.stringify({u:location.href,lib:typeof window.__nn_lib,ext:(window.lib&&lib.config)?JSON.stringify((lib.config.extensions||[]).slice(0,8)):'?'})}catch(e){return '{}'}})()`);
  let o = {}; try { o = JSON.parse(s); } catch(e) {}
  const el = ((Date.now() - t0) / 1000).toFixed(0);
  if (o.u) { if (lastUrl && o.u !== lastUrl) { changes++; out('[' + el + 's] URL CHANGED: ' + o.u); } lastUrl = o.u; }
  if (o.lib && o.lib !== 'object') { reloads++; out('[' + el + 's] LIB GONE (reload?) lib=' + o.lib); }
  else if (o.lib === 'object' && lastLib !== 'object') { reloads++; out('[' + el + 's] LIB RESTORED (reload tick)'); }
  lastLib = o.lib;
  if (i === 2 || i === 7 || i === 14) out('[' + el + 's] ' + JSON.stringify({ u: (o.u || '').slice(0, 60), lib: o.lib, ext: o.ext }));
}
out('[p100ver] url=' + lastUrl + ' urlChanges=' + changes + ' reloadSignals=' + reloads);
out('[p100ver] extensions=' + await evl(`(function(){try{return JSON.stringify((window.lib&&lib.config)?(lib.config.extensions||[]):[])}catch(e){return '[]'}})()`));
ws.close();
