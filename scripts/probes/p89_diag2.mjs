// P89 诊断：新 Edge 干净 profile 上，页面加载链 + game.js tail 是否生效
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') !== -1);
if (!page) { console.log('NO GAME PAGE', JSON.stringify(list.map(t=>t.url)).slice(0,300)); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,160)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,220)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

console.log('url:', await evl(`location.href`));
console.log('scripts:', await evl(`JSON.stringify([...document.querySelectorAll('script')].map(s=>s.src.split('/').pop()).slice(-10))`));
console.log('expose:', await evl(`JSON.stringify({lib:typeof window.__nn_lib, expErr:window.__nn_exposeErr||'(none)'})`));
console.log('ls:', await evl(`JSON.stringify(Object.keys(localStorage).slice(0,10))`));
console.log('\n=== console ==='); for (const l of logs.slice(-18)) console.log(l);
ws.close();