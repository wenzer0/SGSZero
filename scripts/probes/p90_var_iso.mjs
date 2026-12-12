// p90_var_iso.mjs —— 件1 单变量对照：锁定另两个变量，分别只改一个，跑 ≥5 局
// 变量：
//   --toggle : 复刻外部 ui.click.auto() toggle 轮询（p89_l0_final L74 同款，每 4s）
//   --nodcd  : 不设 forbid_videoAnimation、不注入 dcdAnim noop（复现 dcdAnim 异常刷屏）
//   --ignorecache : Page.reload 带 ignoreCache:true（复刻 p89_l0_final L67）
//   --reloop : 每 4s 外部重复调 __NN.loop（复刻 p89_l0_final L74 后半）
//   （缓存策略由静态服务器环境决定，脚本不控制；B 实验直接在这一套运行时配 P87_CACHE=3600）
// 基线（三变量全 off）：= 干净驱动 = L0-A 已有读数 8 局 / 0.62 gpm / 0 STALL
// 输出：l0a-result + STALL 统计（耗时、触发原因）
import fs from 'node:fs';
const TARGET = parseInt(process.argv[2] || '5', 10);
const BUDGET = parseInt(process.argv[3] || '540', 10);
const LOGF = process.argv[4] || 'p90_var_iso.log';
const TOGGLE = process.argv.includes('--toggle');
const NODCD = process.argv.includes('--nodcd');
const NOCACHE = process.argv.includes('--ignorecache');
const RELOOP = process.argv.includes('--reloop');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const out = (line) => { fs.appendFileSync(LOGF, line + '\n'); };

out('[iso] START toggle=' + TOGGLE + ' nodcd=' + NODCD + ' ignorecache=' + NOCACHE + ' reloop=' + RELOOP + ' target=' + TARGET + ' budget=' + BUDGET);
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
let page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
if (!page) { const r = await fetch('http://127.0.0.1:9222/json/new?about:blank', { method: 'PUT' }); const j = await r.json(); page = { webSocketDebuggerUrl: j.webSocketDebuggerUrl, url: 'new-tab' }; }
out('[iso] page=' + page.url);
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise((res, rej) => { const i=++id; const t=setTimeout(()=>{ if(pending.has(i)){ pending.delete(i); rej(new Error('cdp-timeout '+method)); } }, 25000); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception&&r.result.exceptionDetails.exception.description||r.result.exceptionDetails.text||'').slice(0,160); return r.result && r.result.result ? r.result.result.value : 'NULL'; };
await send('Runtime.enable'); await send('Page.enable');

const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
// --nodcd 时 PRE 不含 dcdAnim noop 占位（复现 undefined 异常），含则有
const DCD_NOOP = NODCD ? '' : `\nwindow.dcdAnim = { loadSpine:function(){return null;}, playSpine:function(){return null;}, stopSpine:function(){} };`;
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};${DCD_NOOP}`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });

const t0 = Date.now();
const rel = () => ((Date.now() - t0) / 1000).toFixed(1) + 's';
// phase1 导航
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
let libOk = false;
for (let i = 0; i < 45; i++) {
  await sleep(1500);
  const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){ o = {}; }
  if (o.lib === 'object' && o.dev === true) { libOk = true; out('[' + rel() + '] p1-ready'); break; }
  if (i % 5 === 0) out('[' + rel() + '] p1-wait ' + s);
}
if (!libOk) { out('[FAIL] engine not ready'); process.exit(2); }

// phase2 设 config（--nodcd 时不设 forbid_videoAnimation）
const vidFix = NODCD ? '' : `__nn_game.saveConfig('forbid_videoAnimation', true);`;
await evl(`(() => { try { const g = window.__nn_game; if (g && g.saveConfig) { g.saveConfig('mode','doudizhu'); ${vidFix} } if (window.lib && lib.config && !${NODCD}) lib.config.forbid_videoAnimation = true; } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_games','0'); localStorage.setItem('__nn_loop','1'); return 'ok'; })()`);
await send('Page.reload', NOCACHE ? { ignoreCache: true } : {});
await sleep(1500);

const start = Date.now();
let lastGames = 0, lastDec = 0, stallT0 = 0, stalls = 0, toggleCalls = 0, done = false;
out('[' + rel() + '] phase3 sampling start (toggle=' + TOGGLE + ')');
const deadline = start + BUDGET * 1000;
while (Date.now() < deadline && !done) {
  await sleep(1000);
  const iNow = Math.floor((Date.now() - start) / 1000);
  // --toggle：每 4s 复刻外部 toggle 轮询
  if (TOGGLE && iNow % 4 === 0) {
    const r = await evl(`(() => { try { if (typeof _status!=='undefined'&&!_status.auto && typeof ui!=='undefined'&&ui.click&&typeof ui.click.auto==='function'){ ui.click.auto(); return 'AUTO-CLICKED'; } return 'skip'; } catch(e){ return 'ERR'; } })()`);
    if (r === 'AUTO-CLICKED') toggleCalls++;
  }
  // --reloop：每 4s 复刻外部重复调 __NN.loop（p89_l0_final 的 _loopStarted 模式）
  if (RELOOP && iNow % 4 === 0) {
    await evl(`(() => { try { if (window.__NN && !window.__NN._loopStarted) { window.__NN._loopStarted = true; try { window.__NN.loop ? __NN.loop(${TARGET}) : 0; } catch(e){} } } catch(e){} return ''; })()`);
  }
  const s = await evl(`(() => { try {
    const o = {
      game: typeof window.game,
      players: (window.game&&game.players)?game.players.length:-1,
      me: (window.game&&game.me)?(game.me.name1||game.me.name||'?'):'-',
      ev: (typeof _status!=='undefined'&&_status.event&&_status.event.name)?_status.event.name:'?',
      auto: (typeof _status!=='undefined')?!!_status.auto:'?',
      over: (typeof _status!=='undefined')?!!_status.over:'?',
      games: +(localStorage.getItem('__nn_games')||0),
      dec: window.__NN?__NN.decisions:-1,
      lastDecAgo: (window.__NN&&__NN._lastDecisionAt)?Math.round((Date.now()-__NN._lastDecisionAt)/1000):-1,
      forvid: (window.__nn_lib&&__nn_lib.config)?__nn_lib.config.forbid_videoAnimation:'?',
      body: (document.body&&document.body.innerText||'').replace(/\\s+/g,'').slice(0,14)
    };
    return JSON.stringify(o);
  } catch(e){ return '{}'; } })()`);
  let o = {}; try { if (s && s.indexOf('EXC') !== 0) o = JSON.parse(s); } catch(e){ o = {}; }
  const games = o.games || 0, dec = o.dec || 0;
  const el = (Date.now() - start) / 1000;
  if (games > lastGames) { out('[' + rel() + '] **** game#' + games + ' (elapsed ' + el.toFixed(0) + 's) ****'); lastGames = games; stallT0 = 0; }
  if (dec > lastDec) { lastDec = dec; stallT0 = 0; }
  else if (!stallT0) stallT0 = el;
  if (Math.floor(el) % 45 === 0) out('[' + rel() + '] ' + JSON.stringify(o));
  if (games >= TARGET) { out('[' + rel() + '] PASS: ' + games + '/' + TARGET); done = true; break; }
  if (stallT0 && (el - stallT0) > 150) { stalls++; out('[' + rel() + '] STALL-HARD#' + stalls + ': no progress 150s from ' + stallT0.toFixed(0) + 's (games=' + games + ' dec=' + dec + ' lastDecAgo=' + o.lastDecAgo + ')'); done = true; }
}
const el = (Date.now() - start) / 1000;
out('[iso-result] toggle=' + TOGGLE + ' nodcd=' + NODCD + ' ignorecache=' + NOCACHE + ' reloop=' + RELOOP + ' games=' + lastGames + '/' + TARGET + ' elapsed=' + el.toFixed(0) + 's gpm=' + (lastGames / (el / 60)).toFixed(2) + ' stalls=' + stalls + (TOGGLE ? ' toggleCalls=' + toggleCalls : '') + ' forvid=' + (stalls ? '?' : 'on'));
console.log('[iso-result] toggle=' + TOGGLE + ' nodcd=' + NODCD + ' ignorecache=' + NOCACHE + ' reloop=' + RELOOP + ' games=' + lastGames + '/' + TARGET + ' gpm=' + (lastGames / (el / 60)).toFixed(2) + ' stalls=' + stalls);
ws.close();