// P89 fix15：选将等待自动托管完成 + 观察是否进对局
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

// 轮询 90s：看选将是否被托管完成、是否进入对局（用 body 变化判断 phase）
for (let i = 0; i < 45; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({game:typeof window.game, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  const txt = o.body || '';
  if (txt.indexOf('选择角色') === -1 && txt.indexOf('托管中') !== -1) { console.log('[对局中?] t='+i*2+'s', s); }
  if (o.players > 0 && txt.indexOf('选择') === -1) { console.log('[>>> PLAYERS] t='+i*2+'s', s.substring(0,150)); break; }
  if (i % 5 === 0) console.log('[t='+i*2+'s]', s);
}
ws.close();