// P89 暴露验证（最小）：内联 tail 后 __nn_lib 应可用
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
await send('Runtime.enable'); await send('Page.enable');
const PRE = `window.__dirname=''; localStorage.setItem('noname_inited','nodejs'); localStorage.setItem('exchangever','5.5'); sessionStorage.setItem('no_bilibili','1'); window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);
console.log(JSON.stringify({
  expErr: await evl(`window.__nn_exposeErr || '(none)'`),
  lib: await evl(`typeof window.__nn_lib`),
  game: await evl(`typeof window.__nn_game`),
  ui: await evl(`typeof window.__nn_ui`),
  status: await evl(`typeof window.__nn_status`),
  winLib: await evl(`typeof window.lib`),
  winGame: await evl(`typeof window.game`),
  mode: await evl(`(() => { try { return window.__nn_lib.config.mode; } catch(e){ return 'ERR'; } })()`),
  body: await evl(`(document.body.innerText||'').slice(0,50)`)
}));
ws.close();