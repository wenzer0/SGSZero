// P89 L0 收敛版驱动：从头到尾全自动，禁止鼠标点击
// = about:blank → pre-inject(disable_extension+__dirname) → navigate index.html →
//   等引擎+dev → 设斗地主+directstart+auto → reload → bot.js NN.loop 自动循环
const TARGET = parseInt(process.argv[2] || '3', 10);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const list = await (await fetch('http://127.0.0.1:9222/json')).json();
// 只从「可驱动」页面里选：游戏页(8089) 或 about:blank；跳过 edge:// 与空 url
const page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
if (!page) {
  // 无可用页：用 CDP 新建 about:blank
  console.log('NO DRIVABLE PAGE, creating blank tab');
  const r = await fetch('http://127.0.0.1:9222/json/new?about:blank', { method: 'PUT' }).catch(()=>null);
  if (!r) { console.log('FAIL to create tab'); process.exit(1); }
  const j = await r.json();
  global.__pageUrl = j.webSocketDebuggerUrl;
}
if (!page) {
  // 无可用页：用 CDP 新建 about:blank
  console.log('NO DRIVABLE PAGE, creating blank tab');
  const r = await fetch('http://127.0.0.1:9222/json/new?about:blank', { method: 'PUT' }).catch(()=>null);
  if (!r) { console.log('FAIL to create tab'); process.exit(1); }
  const j = await r.json();
  global.__newTarget = j;
}
const wsUrl = page ? page.webSocketDebuggerUrl : global.__newTarget.webSocketDebuggerUrl;
console.log('[page]', (page ? page.url : 'new-tab'));
const ws = new WebSocket(wsUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,120)); });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e, aw=false) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,200); return r.result && r.result.result ? r.result.result.value : 'NULL'; };
await send('Runtime.enable'); await send('Page.enable');

// PRE：关键三件套（不含 directstart——阶段2再设）
// 保留 AI优化（规则 AI，加速决策）+ 禁劫持弹窗扩展（如真似幻等）
const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
console.log('[p1] navigate index.html (via about:blank 确保 PRE 生效)');
await send('Page.navigate', { url: 'about:blank' });
await sleep(800);
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });

// 等引擎 + dev（最长 60s）
let ready = false;
for (let i = 0; i < 30; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), body:(document.body&&document.body.innerText||'').slice(0,40)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){ o = {}; }
  if (o.lib === 'object' && o.dev === true) { ready = true; console.log('[p1-ready]', s); break; }
  if (i % 5 === 0) console.log('[p1-wait]', s);
}
if (!ready) { console.log('[p1-FAIL] engine not ready'); process.exit(2); }

// 阶段2：设斗地主 + directstart + 开 auto → reload
console.log('[p2] set doudizhu+directstart+auto, reload');
await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) __nn_game.saveConfig('mode','doudizhu'); } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_games','0'); localStorage.setItem('__nn_loop','1'); return 'ok'; })()`);
await evl(`(() => { try { if (typeof _status!=='undefined') _status.auto = true; } catch(e){} return ''; })()`);
await send('Page.reload', { ignoreCache: true });
await sleep(10000);

// 阶段3：等 bot.js 循环跑局
const t0 = Date.now(); let lastDone = -1, lastMove = Date.now();
for (let i = 0; i < 200; i++) {
  await sleep(4000);
  await evl(`(() => { try { if (typeof _status!=='undefined'&&!_status.auto && typeof ui!=='undefined'&&ui.click&&typeof ui.click.auto==='function') ui.click.auto(); } catch(e){} if (window.__NN && !window.__NN._loopStarted) { window.__NN._loopStarted = true; try { window.__NN.loop ? __NN.loop(${TARGET}) : 0; } catch(e){} } return ''; })()`);
  const s = await evl(`(() => { try {
    const n = +(localStorage.getItem('__nn_games')||0);
    return JSON.stringify({done:n, nn:!!(window.__NN&&__NN.ready), players:(typeof game!=='undefined'&&game.players)?game.players.length:-1, ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', body:(document.body&&document.body.innerText||'').slice(0,40)});
  } catch(e){ return '{}'; } })()`);
  let o = {}; try { if (s && s.indexOf('EXC') !== 0) o = JSON.parse(s); } catch(e){ o = {}; }
  const done = o.done || 0;
  if (done > lastDone) { lastDone = done; lastMove = Date.now(); }
  const el = ((Date.now() - t0) / 1000);
  if (done >= TARGET) { console.log('[DONE]', done, '/', TARGET, 'at', el.toFixed(0)+'s'); break; }
  if (Date.now() - lastMove > 240000) { console.log('[STALL]'); break; }
  if (i % 4 === 0) console.log(`[t=${el.toFixed(0)}s] done=${done}/${TARGET} html=${(o.body||'').slice(0,26)}`);
}
const el = ((Date.now() - t0) / 1000);
const gpm = (lastDone || 0) / (el / 60);
console.log(`\n[l0-result] done=${lastDone}/${TARGET} elapsed=${el.toFixed(0)}s gpm=${gpm.toFixed(2)}`);
console.log(`[l0-judge] ≥5局/分钟 → ${gpm >= 5 ? '达标' : '未达'}`);
console.log('\n=== console tail ==='); console.log(logs.slice(-20).join('\n') || '(none)');
ws.close();