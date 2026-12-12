// P87 探针：连 headless Edge CDP(9222)，读页面游戏初始化状态
const sleep = ms => new Promise(r => setTimeout(r, ms));

const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(0); }
console.log('page:', page.url);

const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') {
    logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,200));
  }
  if (m.method === 'Runtime.exceptionThrown') {
    const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,300));
  }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');

// 等 game 出现（最长 120s）
let state = null;
for (let i=0;i<120;i++){
  const r = await send('Runtime.evaluate', { expression: `JSON.stringify({game:typeof window.game, lib:typeof window.lib, players:window.game&&window.game.players?window.game.players.length:-1, title:document.title, txt:(document.body.innerText||'').slice(0,80)})`, returnByValue: true });
  const v = r.result && r.result.result && r.result.result.value;
  if (v) {
    try { const o = JSON.parse(v); if (o.game==='object'){ state=v; console.log('[ready]', v); break; } } catch(e){}
  }
  if (i%15===0) console.log('[wait]', i+'s', v);
  await sleep(1000);
}
console.log('\n=== CONSOLE TAIL ===');
console.log(logs.slice(-30).join('\n') || '(none)');
ws.close();