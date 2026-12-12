// P89 页面状态全览：完整文本 + 弹窗/按钮结构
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
console.log('URL:', await evl('location.href'));
console.log('FULLTXT:', await evl(`(document.body&&document.body.innerText||'').replace(/\\n/g,'|')`));
console.log('DIALOGS:', await evl(`JSON.stringify([...document.querySelectorAll('.dialog')].map(d=>d.innerText.slice(0,100)))`));
console.log('AUTO:', await evl(`(typeof _status!=='undefined')?_status.auto:'?'`));
console.log('EV:', await evl(`(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?'`));
ws.close();