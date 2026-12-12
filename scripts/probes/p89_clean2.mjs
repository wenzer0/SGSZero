// P89 clean2：清 storage → 立即重设 disable_extension 等关键键 → navigate → 验证 __nn_lib
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') !== -1);
if (!page) { console.log('NO GAME PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

// 先清一次（杀掉历史 directstart 残留）
try { await send('Storage.clearDataForOrigin', { origin: 'http://127.0.0.1:8089', storageTypes: 'local_storage,session_storage' }); } catch(e){}

// 关键 pre-inject：__dirname='' + disable_extension=true（阻止如真似幻劫持）+ 版本抑制
const PRE = `window.__dirname='';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
try { await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE }); console.log('pre-inject ok'); } catch(e) { console.log('pre-inject err', e.message); }

// navigate（会触发 index.html → game 链）
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(15000);

console.log('STATE:', await evl(`JSON.stringify({
  url: location.pathname.slice(-25),
  lib: typeof window.__nn_lib, game: typeof window.__nn_game, ui: typeof window.__nn_ui,
  winGame: typeof window.game, expErr: window.__nn_exposeErr || '(none)',
  body: (document.body.innerText||'').slice(0,60)
})`));
ws.close();