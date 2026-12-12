// P89 修复迭代3：抑制 splash/弹窗/更新检查 + __dirname，快速进游戏核心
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
  if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,180));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,200)); }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }); return r.result && r.result.result ? r.result.result.value : null; };
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');

const PRE = `
window.__dirname = ${JSON.stringify(APP)};
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('liulikillVersion','5.5');
// 抑制如真似幻 splash：让 exchangever==exversion 走"已看"分支
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
// 阻断 bilibili 动态检查（离线必败、弹错无妨但别阻塞）
const __noFetch = window.fetch;
window.fetch = function(u, o) {
  try { var s = String(u); if (/bilibili|version|update|check/.test(s)) return Promise.reject(new TypeError('blocked')); } catch(e){}
  return __noFetch.apply(this, arguments);
};
// 抑制 alert/confirm（扩展可能弹）
window.alert = function(){};
window.confirm = function(){ return true; };
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
console.log('[fix] pre-inject: __dirname + splash/update suppression');
await send('Page.reload', { ignoreCache: true });
await sleep(4000);

for (let i = 0; i < 150; i++) {
  await sleep(1000);
  const s = await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, status:typeof window._status, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,70)})`);
  let o = {};
  try { o = JSON.parse(s); } catch(e){}
  if (o.game==='object' && o.lib==='object') { console.log('[READY at', i+'s]', s); break; }
  if (i % 10 === 0) console.log('[t='+i+'s]', s);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-35).join('\n') || '(none)');
ws.close();