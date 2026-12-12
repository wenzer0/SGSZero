// P89 fix14：确认对局状态（players/选将/可否自动继续）
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,300); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

console.log('state:', await evl(`JSON.stringify({game:typeof window.game, players:window.game&&game.players?game.players.length:-1, me:window.game&&game.me?game.me.name:'-', nn:!!(window.__NN&&__NN.ready), body:(document.body.innerText||'').slice(0,80)})`));
// 等 15s 看自动推进
await sleep(15000);
console.log('after15:', await evl(`JSON.stringify({players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,100)})`));
ws.close();