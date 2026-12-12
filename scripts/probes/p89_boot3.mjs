// P89 boot3：boot 在 game.js 同作用域执行——直接引用闭包 game/lib/ui → 打 window → bot.js ready
// 关键：不禁用扩展（AI优化跑全托管），boot 置 vvfast + auto，让 bot.js NN.loop 循环
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,150)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,200)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

// 注意：加载链 = index.html(game/*.js) + bot.js。boot 在 game.js 文末执行，同作用域可直接用 game/lib/ui
const BOOT = `
window.__nn_boot = function () {
  try {
    // game.js 顶层同作用域：game/lib/ui/get/_status 此刻可直接引用（不靠 __nn_*）
    try { lib.config.game_speed='vvfast'; lib.config.animation=false; lib.config.low_performance=true; } catch(e){}
    try { window.game=game; window.lib=lib; window.ui=ui; window.get=get; window._status=_status; } catch(e){}
  } catch(e) {}
};
`;

const PRE = `window.__dirname = '';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
${BOOT}
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
// 先清掉可能残留的 directstart/loop，从菜单干净开始，手动设斗地主模式走 directstart
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(10000);

// 检查 bot.js ready 与全局
const s1 = await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, ui:typeof window.ui, nnReady:!!(window.__NN&&__NN.ready), nn:typeof window.__NN, mode: (function(){ try{ return (typeof lib!=='undefined' && lib.config) ? lib.config.mode : 'no'; }catch(e){return 'err';} })()})`);
console.log('[state]', s1);
console.log('[cfg]', await evl(`(() => { try { return JSON.parse(localStorage.getItem('noname_0.9_config')||'{}').mode||'(none)'; } catch(e){ return 'ERR'; } })()`));

// 设置斗地主 + directstart，reload 免菜单
await evl(`(() => { try { if (typeof game!=='undefined' && game.saveConfig) game.saveConfig('mode','doudizhu'); } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); return 'set'; })()`);
console.log('[direct]', await evl(`localStorage.getItem('noname_0.9_directstart')`));
await send('Page.reload', { ignoreCache: true });
await sleep(8000);

for (let i = 0; i < 70; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({game:typeof window.game, nnReady:!!(window.__NN&&__NN.ready), players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  const txt = o.body || '';
  if (o.players > 0 && txt.indexOf('选择角色') === -1) { console.log('[<<< 对局中] t='+i*2+'s', s); break; }
  if (i % 5 === 0) console.log('[t='+i*2+'s]', s);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-25).join('\n') || '(none)');
ws.close();