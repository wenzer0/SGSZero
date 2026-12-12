// P89 动作注入 v3：直接给当前 chooseButton 事件注入 result（选第一个候选）→ 推进对局
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const tgt = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
if (!tgt) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(tgt.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,200); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable');

async function snap(tag) {
  console.log(tag, await evl(`JSON.stringify({
    ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?',
    auto:(typeof _status!=='undefined')?_status.auto:'?',
    dialogBtns:(typeof _status!=='undefined'&&_status.event&&_status.event.dialog&&_status.event.dialog.buttons)?_status.event.dialog.buttons.length:-1,
    body:(document.body&&document.body.innerText||'').slice(0,45)
  })`));
}

await snap('[s0]');
// 循环：找 chooseButton 事件，注入 result=第一个候选按钮，finish 推进
for (let i = 0; i < 14; i++) {
  await sleep(3000);
  const r = await evl(`(() => {
    try {
      if (typeof _status === 'undefined' || !_status.event) return 'no-ev';
      let ev = _status.event;
      while (ev && ev.name !== 'chooseButton') ev = ev._parent;
      if (!ev) return 'ev=' + _status.event.name;
      // chooseButton 注入：result 结构 = {bool:true, button:[buttons], links:[...]}
      const dlg = ev.dialog;
      if (dlg && dlg.buttons && dlg.buttons.length) {
        const btns = dlg.buttons.slice(0, ev.selectButton && ev.selectButton[0] ? ev.selectButton[0] : 1);
        ev.result = { bool:true, button:[btns], links: get.links ? get.links(btns) : btns };
      } else {
        ev.result = { bool:false };
      }
      if (dlg && dlg.close) dlg.close();
      if (ev.finish) ev.finish();
      if (typeof game !== 'undefined' && game.resume) game.resume();
      _status.auto = true;
      return 'injected: ' + (_status.event ? _status.event.name : 'done');
    } catch(e){ return 'ERR ' + e.message; }
  })()`);
  console.log('[' + (i*3) + 's]', r, await evl(`JSON.stringify({ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', players:(typeof game!=='undefined'&&game.players)?game.players.length:-1})`));
}
ws.close();