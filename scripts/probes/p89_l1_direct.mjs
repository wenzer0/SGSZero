// P89 L1：directstart 免菜单开局（模式=doudizhu 斗地主2v1），验证 players>0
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
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,300); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `
window.__dirname = ${JSON.stringify((process.env.NONAME_APP || ''))};
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
window.alert=function(){}; window.confirm=function(){return true;};
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(6000);

// 设 directstart + mode=doudizhu → reload 免菜单开局
console.log('set direct:', await evl(`(() => { try {
  window.game.saveConfig('mode','doudizhu');
  localStorage.setItem('noname_0.9_directstart','true');
  return 'ok mode=' + ((window.game._config||{}).mode||'?');
} catch(e){ return 'ERR '+e.message; } })()`));
await send('Page.reload', { ignoreCache: true });
await sleep(8000);

for (let i = 0; i < 90; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({game:typeof window.game, players:window.game&&game.players?game.players.length:-1, me:window.game&&game.me?game.me.name:'-', body:(document.body.innerText||'').slice(0,70)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  if (o.players > 0) { console.log('[OPEN at', (i*2)+'s]', s); break; }
  if (i % 5 === 0) console.log('[t='+(i*2)+'s]', s);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-25).join('\n') || '(none)');
ws.close();