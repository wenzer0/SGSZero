// P89 修复迭代2：注入 __dirname 后抓全量 console，定位初始化中断点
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
  if (m.method === 'Runtime.consoleAPICalled') {
    const txt = (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,180);
    logs.push('[' + m.params.type + '] ' + txt);
  }
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,280)); }
  if (m.method === 'Log.entryAdded') logs.push('[LOG] ' + (m.params.entry.text||'').slice(0,180));
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }); return r.result && r.result.result ? r.result.result.value : null; };
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)}; localStorage.setItem('noname_inited','nodejs'); sessionStorage.setItem('Helasisy_isWindow','1');`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.reload', { ignoreCache: true });

// 分阶段等待：先等 body 出现 splash/菜单，再等 game
const phases = [];
for (let i = 0; i < 150; i++) {
  await sleep(1000);
  const s = await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, status:typeof window._status, ui:typeof window.ui, scripts:[...document.querySelectorAll('script')].map(x=>x.src.split('/').pop()).filter(x=>/^(update|config|package|game|index|bot|noname|redirect)\.js$/.test(x)), body:(document.body.innerText||'').slice(0,60)})`);
  let o = {};
  try { o = JSON.parse(s); } catch(e){}
  if (o.game==='object' && o.lib==='object') { console.log('[READY at', i+'s]', s); break; }
  if (i % 10 === 0) console.log('[t='+i+'s]', s);
}
console.log('\n=== ALL CONSOLE ===');
for (const l of logs) console.log(l);
ws.close();