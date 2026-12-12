// P89 清理+验证：清 origin localStorage → 干净注入 → 验证 __nn_lib 内联暴露
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { try { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); return r.result && r.result.result ? r.result.result.value : 'null'; } catch(e) { return 'EVALERR ' + e.message; } };
await send('Runtime.enable'); await send('Page.enable'); await send('Storage.enable');

// 1) 清空 origin storage（杀掉 directstart/扩展残留导致的 reload 循环）
try { await send('Storage.clearDataForOrigin', { origin: 'http://127.0.0.1:8089', storageTypes: 'local_storage,session_storage' }); console.log('storage cleared'); } catch(e) { console.log('clear err', e.message); }

// 2) 干净 pre-inject（不设 directstart！只保 __dirname + exchangever + 防 alert）
const PRE = `window.__dirname=''; localStorage.setItem('noname_inited','nodejs'); localStorage.setItem('exchangever','5.5'); sessionStorage.setItem('no_bilibili','1'); window.alert=function(){}; window.confirm=function(){return true;};`;
try { await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE }); console.log('pre-inject ok'); } catch(e) { console.log('pre-inject err', e.message); }

// 3) navigate（不 reload 循环的前提下）
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(15000);

// 4) 读状态
console.log('STATE:', await evl(`JSON.stringify({
  lib: typeof window.__nn_lib, game: typeof window.__nn_game, ui: typeof window.__nn_ui,
  winGame: typeof window.game, winLib: typeof window.lib,
  expErr: window.__nn_exposeErr || '(none)',
  body: (document.body.innerText||'').slice(0,50)
})`));
ws.close();