// P89 选将注入诊断：枚举事件链 + 尝试调用事件 ai 自动选将
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') !== -1);
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable');

console.log('event chain:', await evl(`(() => {
  try {
    const s = window._status || window.__nn_status;
    if (!s || !s.event) return 'no-status-event';
    const chain = [];
    let ev = s.event;
    for (let i = 0; i < 8 && ev; i++) { chain.push({name: ev.name, fromAi: !!ev._Ai, hasAi: typeof ev.ai === 'function', result: ev.result ? Object.keys(ev.result).slice(0,5) : null}); ev = ev._parent; }
    return JSON.stringify(chain);
  } catch(e){ return 'ERR ' + e.message; }
})()`));
console.log('players:', await evl(`(() => { try { const g = window.__nn_game || window.game; if (!g || !g.players) return 'no-game'; return JSON.stringify(g.players.map(p => ({name:p.name, seat:g.players.indexOf(p), isMine: !!p.isMine, init: p.dataset ? (p.dataset.name||null) : null}))); } catch(e){ return 'ERR ' + e.message; } })()`));
console.log('ui auto btn:', await evl(`(() => { try { return JSON.stringify({hasUi: typeof ui !== 'undefined', autoBtn: !!(ui && ui.auto), clickAuto: typeof (ui && ui.click && ui.click.auto)}); } catch(e){ return 'ERR ' + e.message; } })()`));
// 尝试触发：找当前 chooseButton/chooseCharacter 事件，调用其 ai 决策 → 若成功即自动选将
console.log('try-feed-ai:', await evl(`(() => {
  try {
    const s = window._status || window.__nn_status;
    if (!s || !s.event) return 'no-ev';
    let ev = s.event;
    while (ev && (ev.name !== 'chooseButton' && ev.name !== 'chooseCharacter')) ev = ev._parent;
    if (!ev) return 'no-choose-ev: ' + s.event.name;
    if (typeof ev.ai === 'function' && ev._Ai !== true) {
      let r = ev.ai(s.event.player || game.me);
      if (r && typeof r.then === 'function') { r.then(() => 'ai-async'); return 'ai-called-async'; }
      return 'ai-called: ' + String(r);
    }
    return 'ai:' + typeof ev.ai;
  } catch(e){ return 'ERR ' + e.message; }
})()`));
await sleep(6000);
console.log('after feed:', await evl(`JSON.stringify({body:(document.body&&document.body.innerText||'').slice(0,50)})`));
ws.close();