// P89 修复迭代6：抓响应状态码，确认 update.js 是否 200、链卡在哪
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const net = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Network.responseReceived') {
    try { const u = m.params.response.url; if (/\.js$/.test(u)) net.push('resp ' + m.params.response.status + ' ' + u.split('/').slice(-2).join('/')); } catch(e){}
  }
  if (m.method === 'Network.loadingFailed') {
    try { net.push('FAIL ' + (m.params.errorText||'') + ' ' + (m.params.requestId||'')); } catch(e){}
  }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable'); await send('Network.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)}; localStorage.setItem('noname_inited','nodejs'); sessionStorage.setItem('no_bilibili','1'); localStorage.setItem('exchangever','5.5'); window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.reload', { ignoreCache: true });
await sleep(15000);
console.log('state:', await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, body:(document.body.innerText||'').slice(0,60)})`));
console.log('\n=== NET ==='); for (const n of net.slice(-30)) console.log(n);
console.log('\ncheck scripts:', await evl(`JSON.stringify([...document.querySelectorAll('script')].map(s=>s.src.split('/').pop()).slice(-12))`));
ws.close();