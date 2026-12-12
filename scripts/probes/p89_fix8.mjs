// P89 fix8：看当前页面 URL/文档状态 + 手动链加载的完整错误
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,220));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,400)); }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,300); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

console.log('url:', await evl(`location.href`));
console.log('body head:', await evl(`(document.body.innerHTML||'').slice(0,200)`));
console.log('scripts:', await evl(`JSON.stringify([...document.querySelectorAll('script')].map(s=>s.src))`));

// 手动加载 update.js 并捕获错误细节
const r = await evl(`(async () => {
  const out = {};
  const s = document.createElement('script');
  s.src = new URL('game/update.js', location.href).href;
  s.onload = () => { out.ok = true; out.resolved = s.src; };
  s.onerror = (e) => { out.ok = false; out.resolved = s.src; out.event = String(e); };
  document.head.appendChild(s);
  await new Promise(x => setTimeout(x, 4000));
  out.windowUpdate = typeof window.noname_update;
  return JSON.stringify(out);
})()`, true);
console.log('manual update.js:', r);
console.log('\n=== console ==='); for (const l of logs.slice(-25)) console.log(l);
ws.close();