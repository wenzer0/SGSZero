// P89 纯净观察：auto=true + tick 下，引擎能否自行走完选将进对局（60s）
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const tgt = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
if (!tgt) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(tgt.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable');

for (let i = 0; i < 14; i++) {
  await sleep(5000);
  // 关键修复：ui.click.auto() 是 toggle——只在 auto=false 时调，否则每轮开关闪烁
  await evl(`(() => { try {
    if (typeof _status !== 'undefined' && !_status.auto && typeof ui!=='undefined' && ui.click && typeof ui.click.auto === 'function') ui.click.auto();
  } catch(e){} return ''; })()`);
  const s = await evl(`JSON.stringify({
    auto:(typeof _status!=='undefined')?_status.auto:'?',
    ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?',
    me: (typeof game!=='undefined'&&game.me)?game.me.name:'?',
    players:(typeof game!=='undefined'&&game.players)?game.players.length:-1,
    body:(document.body&&document.body.innerText||'').slice(0,55)
  })`);
  console.log('[' + ((i+1)*5) + 's]', s);
}
ws.close();