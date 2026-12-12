// P89 修复迭代：注入 __dirname 等 Node 全局，观察初始化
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
  if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,220));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,300)); }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }); return r.result && r.result.result ? r.result.result.value : null; };
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');

// 注入 __dirname + 无害 require（纯 web 下让 Electron 分支不报错）
const PRE = `
window.__dirname = ${JSON.stringify(APP)};
try { if (typeof window.require !== 'function') window.require = undefined; } catch(e){}
Object.defineProperty(window, '__dirname', { value: ${JSON.stringify(APP)}, configurable: true, writable: true });
try { sessionStorage.setItem('Helasisy_isWindow','1'); } catch(e){}
try { localStorage.setItem('noname_inited','nodejs'); } catch(e){}
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
console.log('[fix] pre-inject registered');
await send('Page.reload', { ignoreCache: true });
await sleep(4000);

for (let i = 0; i < 120; i++) {
  const s = await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, status:typeof window._status, players:window.game&&game.players?game.players.length:-1, nn:!!(window.__NN&&__NN.ready)})`);
  try { const o = JSON.parse(s); if (o.game==='object' && o.lib==='object') { console.log('[ready]', s); break; } } catch(e){}
  if (i % 15 === 0) console.log('[wait]', i+'s', s);
  await sleep(1000);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-40).join('\n') || '(none)');
ws.close();