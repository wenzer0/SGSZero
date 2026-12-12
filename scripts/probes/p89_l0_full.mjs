// P89 L0 完整驱动：headless 真引擎斗地主 2v1 自动循环 + 吞吐实测
// 流程：暴露全局 → 设 mode=doudizhu + directstart → reload → 选将/对局 → bot 托管 ≈ 连跑 N 局
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const TARGET = parseInt(process.argv[2] || '10', 10);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') !== -1);
if (!page) { console.log('NO GAME PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,150)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,220)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname='';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);
console.log('[init]', await evl(`JSON.stringify({lib:typeof window.__nn_lib, winGame:typeof window.game})`));

// 设斗地主 + directstart → reload 免菜单自动开局
const setr = await evl(`(() => { try {
  const g = window.__nn_game || window.game;
  if (g && g.saveConfig) g.saveConfig('mode','doudizhu');
  localStorage.setItem('noname_0.9_directstart','true');
  return 'mode-set:' + (g?_status||'':'no-g');
} catch(e){ return 'ERR '+e.message; } })()`);
console.log('[setup]', setr, 'direct=', await evl(`localStorage.getItem('noname_0.9_directstart')`));
await send('Page.reload', { ignoreCache: true });
await sleep(10000);

// 进入对局（选将自动托管）→ 打到底 → reloadCurrent 循环
const t0 = Date.now();
let done = 0, lastBody = '', stall = 0;
for (let i = 0; i < 120; i++) {
  await sleep(3000);
  const s = await evl(`JSON.stringify({players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  const txt = o.body || '';
  const inGame = (o.players !== undefined && o.players >= 0 && txt.indexOf('选择角色') === -1 && txt.indexOf('托管中') !== -1);
  if (txt.indexOf('重来') !== -1 || txt.indexOf('托管中') !== -1) {
    // 对局中 UI 出现
    if (txt.indexOf('选择') === -1 || txt.indexOf('杀') !== -1 || txt.indexOf('闪') !== -1) {
      console.log('[GAME] t='+((Date.now()-t0)/1000).toFixed(0)+'s', s.slice(0,180));
      break;
    }
  }
  if (i % 10 === 0) console.log('[t='+((Date.now()-t0)/1000).toFixed(0)+'s]', s.slice(0,140));
}
console.log('\n=== console tail ===');
console.log(logs.slice(-20).join('\n') || '(none)');
ws.close();