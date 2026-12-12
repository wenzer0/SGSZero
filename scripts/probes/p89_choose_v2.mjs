// P89 选将注入 v2：设 auto + 把当前 chooseButton 事件 result='ai' 并 resume → 引擎自动选将
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,220); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable');

console.log('pre:', await evl(`JSON.stringify({auto:(typeof _status!=='undefined')?_status.auto:'?', ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', body:(document.body&&document.body.innerText||'').slice(0,40)})`));

// 注入：auto + 事件 result='ai' + resume（引擎在 step1 自动选将）
const inj = await evl(`(() => {
  try {
    _status.auto = true;
    let ev = _status.event;
    while (ev) { ev._Ai = true; ev = ev._parent; }  // 标记整链 ai
    if (_status.event && _status.event.name !== 'chooseButton') {
      // 找到 chooseButton 事件
      let p = _status.event;
      while (p && p.name !== 'chooseButton') p = p._parent;
      if (p) { p.result = 'ai'; p._Ai = true; }
    } else if (_status.event) {
      _status.event.result = 'ai';
    }
    // 触发 resume
    try { if (game && game.resume) game.resume(); } catch(e){}
    return 'injected';
  } catch(e){ return 'ERR ' + e.message; }
})()`);
console.log('inj:', inj);
await sleep(8000);
console.log('after:', await evl(`JSON.stringify({auto:(typeof _status!=='undefined')?_status.auto:'?', ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', players:window.__nn_game&&__nn_game.players?__nn_game.players.length:-1, body:(document.body&&document.body.innerText||'').slice(0,60)})`));
await sleep(8000);
console.log('after2:', await evl(`JSON.stringify({ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', players:window.__nn_game&&__nn_game.players?__nn_game.players.length:-1, body:(document.body&&document.body.innerText||'').slice(0,60)})`));
ws.close();