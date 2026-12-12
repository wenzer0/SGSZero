// P89 修复迭代5：极简——只注入 __dirname + noname_inited，观察 game.js 请求与报错
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,200));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,300)); }
  if (m.method === 'Network.requestWillBeSent') {
    try { const u = m.params.request.url; if (/\.js$/.test(u) && /update|config|package|game|noname|redirect/.test(u)) logs.push('[NET] ' + u.split('/').slice(-2).join('/')); } catch(e){}
  }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); return r.result && r.result.result ? r.result.result.value : (r.result && r.result.exceptionDetails ? 'EXC:'+(r.result.exceptionDetails.text||'') : 'null'); };
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable'); await send('Network.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)}; localStorage.setItem('noname_inited','nodejs'); sessionStorage.setItem('no_bilibili','1'); localStorage.setItem('exchangever','5.5'); window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.reload', { ignoreCache: true });
await sleep(8000);

console.log('g1:', await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, st:typeof _status, scripts:[...document.querySelectorAll('script')].map(s=>s.src.split('/').pop()).slice(-10), body:(document.body.innerText||'').slice(0,60)})`));
await sleep(8000);
console.log('g2:', await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, st:typeof _status, scripts:[...document.querySelectorAll('script')].map(s=>s.src.split('/').pop()).slice(-10)})`));
console.log('\n=== NET/console ===');
for (const l of logs.slice(-40)) console.log(l);
ws.close();