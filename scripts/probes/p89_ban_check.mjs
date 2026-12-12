// P89 诊断 bannedExtensions：确认数组形态与 game.js 预期（需 contains 方法）
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') !== -1);
if (!page) { console.log('NO GAME PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable');

console.log('banned type:', await evl(`typeof window.bannedExtensions`));
console.log('banned isArr:', await evl(`Array.isArray(window.bannedExtensions)`));
console.log('banned contains:', await evl(`typeof (window.bannedExtensions||{}).contains`));
console.log('banned canon:', await evl(`(function(){ try { return window.bannedExtensions.indexOf('如真似幻')>=0 ? 'HAS-如真似幻' : 'MISSING'; } catch(e){ return 'ERR'; } })()`));
ws.close();