// P90 件1：headless 连续跑局阶段化诊断 —— 把 STALL 精确到「第几步卡住」
// 阶段：页面加载(readyState) / game初始化(dev+__nn_lib) / directstart开局(players>0)
//       / 第一个决策(decisions>0) / 局间续跑(games 递增) / 死恢复(内置看门狗)
// 用法：node p90_stall_diag.mjs [目标局数] [秒数上限]
const TARGET = parseInt(process.argv[2] || '5', 10);
const BUDGET = parseInt(process.argv[3] || '540', 10); // 秒
const sleep = ms => new Promise(r => setTimeout(r, ms));

const list = await (await fetch('http://127.0.0.1:9222/json')).json();
let page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
if (!page) {
  const r = await fetch('http://127.0.0.1:9222/json/new?about:blank', { method: 'PUT' });
  if (!r) { console.log('FAIL create tab'); process.exit(1); }
  const j = await r.json();
  page = { webSocketDebuggerUrl: j.webSocketDebuggerUrl, url: 'new-tab' };
}
console.log('[diag] page:', page.url);
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
const events = []; // 页面级事件时间线
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') {
    const line = (m.params.args||[]).map(a=>a.value??a.description??'').join(' ');
    events.push({ t: Date.now(), kind: 'console', line: line.slice(0,140) });
  }
  if (m.method === 'Runtime.exceptionThrown') {
    const d = m.params.exceptionDetails;
    events.push({ t: Date.now(), kind: 'EXC', line: (d.exception&&d.exception.description||d.text||'').slice(0,200) });
  }
  if (m.method === 'Page.loadEventFired') events.push({ t: Date.now(), kind: 'loadEventFired' });
  if (m.method === 'Page.frameNavigated') events.push({ t: Date.now(), kind: 'navigated', line: (m.params.frame&&m.params.frame.url||'').slice(0,80) });
  if (m.method === 'Page.frameStoppedLoading') events.push({ t: Date.now(), kind: 'stoppedLoading' });
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception&&r.result.exceptionDetails.exception.description||r.result.exceptionDetails.text||'').slice(0,160); return r.result && r.result.result ? r.result.result.value : 'NULL'; };
await send('Runtime.enable'); await send('Page.enable');

// PRE：每文档注入（reload 后仍生效）
const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });

// 开始计时基准
const t0 = Date.now();
const rel = s => ((Date.now() - t0) / 1000).toFixed(1) + 's';

// 阶段1：干净导航
console.log('[' + rel() + '] phase1 navigate index.html');
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
let libOk = false;
for (let i = 0; i < 45; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game, body:(document.body&&document.body.innerText||'').slice(0,24)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){ o = {}; }
  if (o.lib === 'object' && o.dev === true) { libOk = true; console.log('[' + rel() + '] p1-ready', s); break; }
  if (i % 5 === 0) console.log('[' + rel() + '] p1-wait', s);
}
if (!libOk) { console.log('[diag] FAIL: engine not ready'); process.exit(2); }

// 阶段2：设斗地主+directstart+清计数 → reload（keepCache=true，基线）
console.log('[' + rel() + '] phase2 set doudizhu+directstart, reload');
await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) __nn_game.saveConfig('mode','doudizhu'); } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_games','0'); localStorage.setItem('__nn_loop','1'); return 'ok'; })()`);
await send('Page.reload', {}); // ignoreCache 默认 false
await sleep(2000);

// 阶段3：1s 采样，细分阶段状态机
const stage = { 'init': 0, 'pageLoaded': 0, 'gameReady': 0, 'gameInit': 0, 'inGame': 0, 'firstDec': 0, 'gameOver': 0 };
let lastGames = 0, lastDec = 0, lastState = '';
const zero = Date.now();
const start = Date.now();
console.log('[' + rel() + '] phase3 sampling start');
const deadline = start + BUDGET * 1000;
while (Date.now() < deadline) {
  await sleep(1000);
  const s = await evl(`(() => { try {
    const o = {
      ds: document.readyState,
      lib: typeof window.__nn_lib,
      dev: (window.__nn_lib&&__nn_lib.config)?__nn_lib.config.dev:'?',
      game: typeof window.game,
      players: (window.game&&game.players)?game.players.length:-1,
      me: (window.game&&game.me)?(game.me.name1||game.me.name||'?'):'-',
      round: (window.game&&typeof game.roundNumber==='number')?game.roundNumber:-1,
      phaseName: (typeof _status!=='undefined'&&_status.event&&_status.event.name)?_status.event.name:'?',
      auto: (typeof _status!=='undefined')?!!_status.auto:'?',
      over: (typeof _status!=='undefined')?!!_status.over:'?',
      games: +(localStorage.getItem('__nn_games')||0),
      loop: localStorage.getItem('__nn_loop')||'?',
      nn: !!(window.__NN&&__NN.ready),
      dec: window.__NN?__NN.decisions:-1,
      lastDecAgo: (window.__NN&&__NN._lastDecisionAt)?Math.round((Date.now()-__NN._lastDecisionAt)/1000):-1,
      hookErr: window.__nn_exposeErr||null,
      body: (document.body&&document.body.innerText||'').slice(0,20)
    };
    return JSON.stringify(o);
  } catch(e){ return '{}'; } })()`);
  let o = {}; try { if (s && s.indexOf('EXC') !== 0) o = JSON.parse(s); } catch(e){ o = {}; }

  const st = [];
  st.push('ds=' + (o.ds||'?'));
  if (o.lib === 'object') stage.gameReady++;
  if ((o.players || 0) > 0) stage.inGame++;
  if ((o.dec || 0) > 0) stage.firstDec++;
  if (o.over) stage.gameOver++;
  st.push('players=' + (o.players ?? '?'));
  st.push('ev=' + (o.phaseName || '?'));
  st.push('auto=' + (o.auto === undefined ? '?' : o.auto));
  st.push('over=' + (o.over === undefined ? '?' : o.over));
  st.push('games=' + (o.games ?? '?'));
  st.push('nn=' + (o.nn ? 'y' : 'n') + '/' + (o.dec ?? '?') + 'd');
  if ((o.lastDecAgo ?? -1) >= 0) st.push('lastDec=' + o.lastDecAgo + 's');
  if (o.game === 'object' && (o.dev !== true)) st.push('DEV=OFF!');
  if (o.hookErr) st.push('exposeErr=' + o.hookErr);
  st.push('body=' + (o.body || '').replace(/\s+/g, ''));
  const line = st.join(' ');
  if (line !== lastState) { console.log('[' + rel() + '] ' + line); lastState = line; }

  if ((o.games || 0) > lastGames) { lastGames = o.games || 0; console.log('[' + rel() + '] *** 局完成，games=' + lastGames + ' ***'); }
  if ((o.dec || 0) > lastDec) { lastDec = o.dec || 0; }
  if ((o.games || 0) >= TARGET) { console.log('[' + rel() + '] PASS candidate: completed ' + (o.games||0) + '/' + TARGET); break; }
  // 硬冻结：页面完全无反应 60s（readyState 不再变 + games 不涨 + dec 不涨）
}

const el = (Date.now() - start) / 1000;
console.log('\n=== stage 统计（各阶段观测到的秒数） ===');
console.log(JSON.stringify(stage));
console.log('=== 事件时间线（前 40 条） ===');
for (const e of events.slice(0, 40)) console.log('[' + ((e.t - t0) / 1000).toFixed(1) + 's] ' + e.kind + (e.line ? ' ' + e.line : ''));
console.log('=== 事件时间线（40 条后，最多 60 条） ===');
for (const e of events.slice(40, 100)) console.log('[' + ((e.t - t0) / 1000).toFixed(1) + 's] ' + e.kind + (e.line ? ' ' + e.line : ''));
console.log('\n[diag-result] elapsed=' + el.toFixed(0) + 's games=' + lastGames + ' decisions=' + lastDec);
ws.close();