// P89 L1 探测2：查 mode/directstart 存储形态 + 开局入口函数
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
await send('Runtime.enable');

console.log('ls-mode:', await evl(`(() => { let o={}; for (let i=0;i<localStorage.length;i++){ const k=localStorage.key(i); if(/mode|direct|config/.test(k)) o[k]=String(localStorage.getItem(k)).slice(0,80); } return JSON.stringify(o); })()`));
console.log('game start fns:', await evl(`JSON.stringify(Object.keys(window.game).filter(k=>/start|begin|create|open|play|choose/i.test(k)).slice(0,30))`));
console.log('game saveConfig:', await evl(`typeof window.game.saveConfig`));
console.log('game mode prop:', await evl(`(() => { const g=window.game; return JSON.stringify({mode: g.mode, configmode: g.config&&g.config.mode, _mode: g._mode, cs: Object.keys(g).filter(k=>k.indexOf('mode')>=0).slice(0,10)}); })()`));
console.log('body buttons:', await evl(`JSON.stringify([...document.querySelectorAll('div')].map(d=>(d.innerText||'').trim()).filter(t=>t==='开始'||t==='斗地主'||t==='单挑'||t==='休闲').slice(0,10))`));
ws.close();