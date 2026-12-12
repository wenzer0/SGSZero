// p90_l0b_wd.mjs —— L0-B 实例驱动 + 运行时 watchdog（系统级修复，替代「人工关 tab」）
// 健康模型：
//   healthy probe（轻量 evaluate）每 PROBE_MS 一次，单次超时 ZAP_MS 即判定该页无响应
//   （主线程占死 → evaluate 排队）。连续 ZAP_N 次超时 → 隔离：
//     HTTP /json/close/<targetId> 关僵尸 tab（浏览器级，无需页面响应）
//     → /json/new?about:blank 开新 tab → 重灌 PRE+导航+配置 → 恢复采样
//   localStorage 同 profile 共享 → __nn_games / __nn_loop / config 自动延续，计数连续。
//   bot.js 内置 90s 看门狗（reloadCurrent）仍工作；本 watchdog 兜「页面无响应」与
//   「150s+ 无进展」两层。
// 用法: node p90_l0b_wd.mjs <PORT> <TARGET> <BUDGET秒> <LOGF> [probeMs] [zapMs]
import fs from 'node:fs';
const PORT = parseInt(process.argv[2] || '9222', 10);
const TARGET = parseInt(process.argv[3] || '99', 10);
const BUDGET = parseInt(process.argv[4] || '360', 10);
const LOGF = process.argv[5] || ('p90_wd_' + PORT + '.log');
const PROBE_MS = parseInt(process.argv[6] || '2500', 10);
const ZAP_MS = parseInt(process.argv[7] || '8000', 10);
const BASE = 'http://127.0.0.1:8089/index.html';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const out = (line) => { fs.appendFileSync(LOGF, line + '\n'); };
out('[wd] start port=' + PORT + ' target=' + TARGET + ' budget=' + BUDGET + ' probe=' + PROBE_MS + ' zap=' + ZAP_MS + ' pid=' + process.pid + ' t0=' + Date.now());

const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
window.dcdAnim = { loadSpine:function(){return null;}, playSpine:function(){return null;}, stopSpine:function(){} };`;

let ws = null, id = 0, pending = new Map();
let currentTabId = null, zaps = 0, isolates = 0, lastReloadT = 0;
const tStart = Date.now();
const relS = (t0) => ((t0 - tStart) / 1000).toFixed(1) + 's';
const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => {
  const i = ++id;
  const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TIMEOUT ' + method)); } }, ms);
  pending.set(i, m => { clearTimeout(t); res(m); });
  try { ws.send(JSON.stringify({ id: i, method, params })); } catch (e) { clearTimeout(t); pending.delete(i); rej(new Error('send-fail ' + e.message)); }
});
const evlQuick = async (expr, ms) => {
  try {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true }, ms);
    if (r.result && r.result.exceptionDetails) return 'EXC';
    const v = r.result && r.result.result ? r.result.result.value : null;
    return v === null || v === undefined ? 'NULL' : v;
  } catch (e) { return 'TIMEOUT:' + e.message; }
};
const listPages = async () => {
  try { return (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).filter(t => t.type === 'page'); }
  catch (e) { return []; }
};
const closeTabById = async (tid) => { try { await fetch(`http://127.0.0.1:${PORT}/json/close/${tid}`); } catch (e) {} };
const newBlank = async () => {
  const r = await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' }).catch(() => null);
  return r ? r.json() : null;
};

async function connect(pageInfo) {
  if (ws) { try { ws.close(); } catch (e) {} }
  ws = new WebSocket(pageInfo.webSocketDebuggerUrl);
  id = 0; pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await send('Runtime.enable', {}).catch(() => {});
  await send('Page.enable', {}).catch(() => {});
  currentTabId = pageInfo.id || null;
}

async function prime() {
  // 决不复用现有 8089 页：遗留页可能僵尸（主线程占死时 Page.navigate 不生效）。
  // watchdog 启动即全关遗留 8089 tab + 新建干净 tab —— 「关 tab」从人工步骤固化为
  // watchdog 内部自动步骤（无人值守长跑的启动态防护）。
  if (ws) { try { ws.close(); } catch (e) {} }
  const pages = await listPages();
  let closed = 0;
  for (const p of pages) {
    if (p.url.indexOf('127.0.0.1:8089') !== -1) { await closeTabById(p.id).catch(() => {}); closed++; }
  }
  out('[' + relS(Date.now()) + '] prime: closed ' + closed + ' legacy 8089 page(s)');
  await sleep(1000);
  const nb = await newBlank();
  if (!nb) { out('[' + relS(Date.now()) + '] FAIL newBlank'); process.exit(5); }
  await connect(nb);
  // PRE 注入（对每个新文档都生效）
  await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE }).catch(() => {});
  out('[' + relS(Date.now()) + '] prime nav ' + BASE);
  await send('Page.navigate', { url: BASE }).catch(() => {});
  let ok = false;
  for (let i = 0; i < 80; i++) {
    await sleep(1200);
    const s = await evlQuick(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game})`, 6000);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (o.lib === 'object' && o.dev === true) { ok = true; break; }
    if (i % 10 === 9) out('[' + relS(Date.now()) + '] prime wait ' + i + ' ' + s);
  }
  if (!ok) { out('[' + relS(Date.now()) + '] FAIL prime engine not ready'); process.exit(2); }
  await evlQuick(`(() => { try { const g = window.__nn_game; if (g && g.saveConfig) { g.saveConfig('mode','doudizhu'); g.saveConfig('forbid_videoAnimation', true); } if (window.lib && lib.config) lib.config.forbid_videoAnimation = true; localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_loop','1'); localStorage.setItem('__nn_games','0'); } catch(e){} return 'ok'; })()`, 6000);
  await send('Page.reload', {}).catch(() => {});
  await sleep(1500);
  out('[' + relS(Date.now()) + '] primed, reload issued (games reset)');
}

async function isolate(reason) {
  isolates++;
  const tNow = Date.now();
  out('[' + relS(tNow) + '] ISOLATE#' + isolates + ' reason=' + reason + ' (close ' + currentTabId + ', reopen)');
  if (currentTabId) await closeTabById(currentTabId).catch(() => {});
  currentTabId = null;
  await sleep(1200);
  const nb = await newBlank();
  if (!nb) { out('[' + relS(Date.now()) + '] isolate: newBlank FAIL, retry in 5s'); await sleep(5000); return; }
  await connect(nb);
  await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE }).catch(() => {});
  await send('Page.navigate', { url: BASE }).catch(() => {});
  let ok = false;
  for (let i = 0; i < 60; i++) {
    await sleep(1200);
    const s = await evlQuick(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game})`, 6000);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (o.lib === 'object' && o.dev === true) { ok = true; break; }
  }
  if (!ok) { out('[' + relS(Date.now()) + '] isolate resume FAIL engine not ready'); return; }
  await evlQuick(`(() => { try { const g = window.__nn_game; if (g && g.saveConfig) { g.saveConfig('mode','doudizhu'); g.saveConfig('forbid_videoAnimation', true); } if (window.lib && lib.config) lib.config.forbid_videoAnimation = true; localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_loop','1'); } catch(e){} return 'ok'; })()`, 6000);
  await send('Page.reload', {}).catch(() => {});
  await sleep(1500);
  lastReloadT = Date.now();
  out('[' + relS(lastReloadT) + '] ISOLATE recovery done (took ' + ((lastReloadT - tNow) / 1000).toFixed(0) + 's)');
}

// --- 主流程 ---
await prime();
const start = Date.now();
out('[' + relS(start) + '] window start, budget=' + BUDGET);
// 取 games 基数（localStorage 可能带历史值，避免旧计数误判局完成）
let base = 0;
for (let i = 0; i < 20; i++) {
  const s0 = await evlQuick(`(() => { try { return String(localStorage.getItem('__nn_games')||0); } catch(e){ return '0'; } })()`, 6000);
  if (s0 && s0.indexOf('TIMEOUT') !== 0) { const v = parseInt(s0, 10); if (!isNaN(v)) { base = v; break; } }
  await sleep(1000);
}
out('[' + relS(Date.now()) + '] games base=' + base);
let lastGames = base, lastDec = 0, stallT0 = 0, done = false, z = 0;
let state = null;
out('[' + relS(start) + '] window start, budget=' + BUDGET);
const deadline = start + BUDGET * 1000;
while (Date.now() < deadline && !done) {
  await sleep(PROBE_MS);
  const s = await evlQuick(`(() => { try {
    const o = { game: typeof window.game, players:(window.game&&game.players)?game.players.length:-1,
      me:(window.game&&game.me)?(game.me.name1||game.me.name||'?'):'-',
      ev:(typeof _status!=='undefined'&&_status.event&&_status.event.name)?_status.event.name:'?',
      auto:(typeof _status!=='undefined')?!!_status.auto:'?',
      over:(typeof _status!=='undefined')?!!_status.over:'?',
      games:+(localStorage.getItem('__nn_games')||0),
      dec:window.__NN?__NN.decisions:-1,
      lastDecAgo:(window.__NN&&__NN._lastDecisionAt)?Math.round((Date.now()-__NN._lastDecisionAt)/1000):-1 };
    return JSON.stringify(o);
  } catch(e){ return '{}'; } })()`, 6000);
  if (typeof s === 'string' && s.indexOf('TIMEOUT') === 0) {
    z++;
    out('[' + relS(Date.now()) + '] probe TIMEOUT#' + z + ' (' + s.slice(0, 40) + ')');
    if (z >= 2) { await isolate('probe-timeout'); z = 0; state = null; }
    continue;
  }
  z = 0;
  let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
  const games = o.games || 0, dec = o.dec || 0;
  const el = (Date.now() - start) / 1000;
  if (games > lastGames) { out('[' + relS(Date.now()) + '] **** game#' + games + ' (elapsed ' + el.toFixed(0) + 's) ****'); lastGames = games; stallT0 = 0; }
  if (dec > lastDec) { lastDec = dec; stallT0 = 0; }
  else if (!stallT0) stallT0 = el;
  state = o;
  if (games >= TARGET) { out('[' + relS(Date.now()) + '] PASS: ' + games + '/' + TARGET); done = true; break; }
  if (stallT0 && (el - stallT0) > 150) { out('[' + relS(Date.now()) + '] STALL-HARD: no progress 150s (games=' + games + ' dec=' + dec + ')'); await isolate('stall'); stallT0 = 0; }
}
const el = (Date.now() - start) / 1000;
out('[wd-result] port=' + PORT + ' games=' + lastGames + '/' + TARGET + ' elapsed=' + el.toFixed(0) + 's gpm=' + (lastGames / (el / 60)).toFixed(2) + ' isolates=' + isolates);
console.log('[wd-result] port=' + PORT + ' games=' + lastGames + ' gpm=' + (lastGames / (el / 60)).toFixed(2) + ' isolates=' + isolates);
if (ws) { try { ws.close(); } catch (e) {} }