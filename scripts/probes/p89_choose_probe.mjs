// P89 选将自动推进：读 status/auto + 手动触发自由选将（点可选武将→确认）
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') !== -1);
if (!page) { console.log('NO GAME PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,300); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

console.log('status:', await evl(`JSON.stringify({
  game: typeof window.game, lib: typeof window.game ? undefined : 'n/a',
  auto: (typeof _status !== 'undefined') ? _status.auto : 'no-_status',
  imchoosing: (typeof _status !== 'undefined' && _status.imchoosing),
  eventName: (typeof _status !== 'undefined' && _status.event) ? _status.event.name : 'no-event',
  players: window.game && game.players ? game.players.length : 'no-game',
  me: window.game && game.me ? game.me.name : 'no-me'
})`));
// 尝试直接调用 game.chooseCharacter 或触发选将确认（斗地主 start 后选将）
console.log('evt:', await evl(`(() => { try { const s = (typeof _status!=='undefined')?_status:null; if (!s||!s.event) return 'no-status'; return JSON.stringify({evName: s.event.name, evPlayer: s.event.player?s.event.player.name:'?', evType: s.event.type||'?'}); } catch(e){ return 'ERR '+e.message; } })()`));
// 尝试 auto 推进：ui.click.auto 或事件 finish
console.log('tryAuto:', await evl(`(() => { try {
  if (typeof ui !== 'undefined' && ui.click && ui.click.auto) { ui.click.auto(); return 'clicked-auto'; }
  return 'no-ui-auto';
} catch(e){ return 'ERR '+e.message; } })()`));
await sleep(4000);
console.log('after:', await evl(`JSON.stringify({auto:(typeof _status!=='undefined')?_status.auto:'?', body:(document.body.innerText||'').slice(0,60)})`));
ws.close();