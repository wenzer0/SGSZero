// P89 当前页面状态快探（不 navigate，直接读）
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const tgt = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
if (!tgt) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(tgt.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC'; return r.result && r.result.result ? r.result.result.value : 'NULL'; };
await send('Runtime.enable');
console.log('RESULT:', await evl(`JSON.stringify({
  url: location.pathname,
  lib: typeof window.__nn_lib,
  game: typeof window.game,
  dev: (function(){ try { return window.__nn_lib ? __nn_lib.config.dev : 'no-lib'; } catch(e){ return 'ERR'; } })(),
  body: (document.body&&document.body.innerText||'').slice(0,60)
})`));
ws.close();