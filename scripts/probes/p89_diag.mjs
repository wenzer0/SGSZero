// P89 L0 诊断：reload 后 redirect 链/脚本列表/报错
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,250));
  if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; logs.push('[EXC] ' + (d.exception&&d.exception.description||d.text||'').slice(0,400)); }
  if (m.method === 'Log.entryAdded') logs.push('[LOG] ' + (m.params.entry.text||'').slice(0,250));
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); return r.result && r.result.result ? r.result.result.value : null; };
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');

// 当前页面脚本清单 + localStorage
console.log('[diag] scripts:', await evl(`JSON.stringify([...document.querySelectorAll('script')].map(s=>s.src.split('/').pop()).slice(-15))`));
console.log('[diag] ls:', await evl(`JSON.stringify((()=>{let o={};for(let i=0;i<localStorage.length;i++){const k=localStorage.key(i);o[k]=localStorage.getItem(k).slice(0,60);}return o})())`));

// 手动触发 redirect 加载链（update→config→package→game）
const chain = await evl(`(async () => {
  const load = (src) => new Promise((res, rej) => { const s=document.createElement('script'); s.src='game/'+src+'.js'; s.onload=res; s.onerror=()=>rej(new Error('fail '+src)); document.head.appendChild(s); });
  const r = {};
  for (const f of ['update','config','package','game']) {
    try { await load(f); r[f]='ok'; } catch(e){ r[f]='ERR:'+e.message; break; }
  }
  await new Promise(x=>setTimeout(x,5000));
  r.afterGame = typeof window.game;
  r.afterLib = typeof window.lib;
  r.afterStatus = typeof window._status;
  return JSON.stringify(r);
})()`);
console.log('[diag] chain:', chain);
await sleep(4000);
console.log('[diag] after-4s:', await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, status:typeof window._status, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,80)})`));
console.log('\n=== console tail ===');
console.log(logs.slice(-30).join('\n') || '(none)');
ws.close();