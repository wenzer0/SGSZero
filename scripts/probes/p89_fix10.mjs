// P89 修复迭代10：用真入口 index.html（直接加载 game 链），看完整初始化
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
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,300); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `
window.__dirname = ${JSON.stringify(APP)};
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){};
window.confirm=function(){return true;};
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
// Page.navigate 到 index.html（真入口），不是 reload
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(5000);

for (let i = 0; i < 150; i++) {
  await sleep(1000);
  const s = await evl(`JSON.stringify({url:location.pathname.slice(-20), game:typeof window.game, lib:typeof window.lib, st:typeof _status, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`);
  let o = {};
  try { o = JSON.parse(s); } catch(e){}
  if (o.game==='object' && o.lib==='object') { console.log('[READY at', i+'s]', s); break; }
  if (i % 10 === 0) console.log('[t='+i+'s]', s);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-30).join('\n') || '(none)');
ws.close();