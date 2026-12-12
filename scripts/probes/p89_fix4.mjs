// P89 修复迭代4：逐步手动加载链，定位 update→config→package→game 断点
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,200));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,250)); }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }); return r.result && r.result.result ? r.result.result.value : null; };
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)}; localStorage.setItem('noname_inited','nodejs'); sessionStorage.setItem('Helasisy_isWindow','1'); localStorage.setItem('exchangever','5.5'); sessionStorage.setItem('no_bilibili','1'); window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.reload', { ignoreCache: true });
await sleep(5000);

// 手动逐级加载链（每步 3s）
const step = async (f) => {
  const r = await evl(`(async () => { const out={}; const load=(src)=>{ out[src]='loading'; return new Promise((res,rej)=>{ const s=document.createElement('script'); s.src='game/'+src+'.js'; s.onload=()=>{out[src]='ok'; res();}; s.onerror=()=>{out[src]='ERR404'; rej(new Error(src));}; document.head.appendChild(s); }); }; ${f} return JSON.stringify(out); })()`);
  return r;
};
console.log('[load] update:', await step(`await load('update');`));
console.log('[load] config:', await step(`await load('config');`));
console.log('[load] package:', await step(`await load('package');`));
await sleep(3000);
console.log('[load] before game:', await evl(`JSON.stringify({scripts:[...document.querySelectorAll('script')].map(s=>s.src.split('/').pop()).slice(-12), body:(document.body.innerText||'').slice(0,80)})`));
console.log('[load] game:', await step(`await load('game');`));
await sleep(10000);
console.log('[load] after game+10s:', await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, status:typeof window._status, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,100)})`));
console.log('\n=== console tail ===');
console.log(logs.slice(-40).join('\n') || '(none)');
ws.close();