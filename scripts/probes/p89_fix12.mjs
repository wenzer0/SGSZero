// P89 fix12：查页面实际加载的 game.js 是否含暴露代码、有无多副本
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,200); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable');

console.log('scripts:', await evl(`JSON.stringify([...document.querySelectorAll('script')].map(s=>s.src))`));
console.log('expose fn:', await evl(`typeof window.__nn_expose + ' / ' + typeof window.__nn_game + ' / ' + typeof window.__nn_lib`));
console.log('winGame:', await evl(`typeof window.game`));
console.log('nn ready:', await evl(`JSON.stringify({ready:!!(window.__NN&&__NN.ready), nn:typeof window.__NN})`));
ws.close();