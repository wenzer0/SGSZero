// P89 L1 探测：菜单就绪后，程序化开局（禁鼠标点击）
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

console.log('state:', await evl(`JSON.stringify({game:typeof window.game, body:(document.body.innerText||'').slice(0,60), menuVisible: typeof window.game, keys: window.game?Object.keys(window.game).filter(k=>/start|begin|create|loadMode|switchMode|chooseMode|startGame/i.test(k)).slice(0,20):[]})`));
// 探测 ui.click 启动入口（无名杀 UI 启动逻辑）
console.log('ui probe:', await evl(`(() => { try { const u = window.game && game.ui ? game.ui : null; return JSON.stringify({hasUi: !!u, uiclick: u&&u.click?Object.keys(u.click).slice(0,25):[]}); } catch(e){ return 'ERR '+e.message; } })()`));
// 尝试直接调 loadModeAsync('doudizhu') 程序化进模式
console.log('switch:', await evl(`(() => { try { window.game.loadModeAsync('doudizhu', function(){ window.__modeLoaded = true; }); return 'called'; } catch(e){ return 'ERR '+e.message; } })()`));
await sleep(6000);
console.log('after mode load:', await evl(`JSON.stringify({modeLoaded: !!window.__modeLoaded, players: window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,80)})`));
console.log('\n=== console ==='); for (const l of logs.slice(-20)) console.log(l);
ws.close();