// P89 修复迭代7：手动完整加载链 + 抓 game.js 执行异常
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
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,350)); }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || '').slice(0,200); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)}; localStorage.setItem('noname_inited','nodejs'); sessionStorage.setItem('no_bilibili','1'); localStorage.setItem('exchangever','5.5'); window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.reload', { ignoreCache: true });
await sleep(6000);

// 手动加载链（顺序，含路径依赖），每步等待 onload
const chain = await evl(`(async () => {
  const out = {};
  const load = (src) => new Promise((res, rej) => {
    const s = document.createElement('script');
    s.src = 'game/' + src + '.js';
    s.onload = () => { out[src] = 'ok'; res(); };
    s.onerror = () => { out[src] = 'ERR'; rej(new Error(src)); };
    document.head.appendChild(s);
  });
  for (const f of ['update','config','package']) {
    try { await load(f); } catch(e){ out[f] = 'FAIL'; break; }
  }
  // game.js 单独加载后等 25s（2MB 大文件 + 初始化）
  try { await load('game'); out.game = 'ok'; } catch(e){ out.game = 'FAIL'; }
  await new Promise(r => setTimeout(r, 25000));
  out.game2 = typeof window.game;
  out.lib = typeof window.lib;
  out.status = typeof window._status;
  out.players = (window.game && window.game.players) ? window.game.players.length : -1;
  return JSON.stringify(out);
})()`, true);
console.log('chain:', chain);

// 初始化可能还在跑，再等 30s
await sleep(30000);
console.log('after +30s:', await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, status:typeof window._status, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,80)})`));
console.log('\n=== EXC/CONSOLE ===');
for (const l of logs.filter(x=>/EXC|error|warn/.test(x)).slice(-40)) console.log(l);
ws.close();