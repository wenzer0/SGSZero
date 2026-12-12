// p90_l0b_inst.mjs —— L0-B 多实例实测：单实例驱动（端口参数化，复用干净驱动逻辑）
// 用法: node p90_l0b_inst.mjs <CDP_PORT> <TARGET> <BUDGET秒> <LOGF>
import fs from 'node:fs';
const PORT = parseInt(process.argv[2] || '9222', 10);
const TARGET = parseInt(process.argv[3] || '6', 10);
const BUDGET = parseInt(process.argv[4] || '420', 10);
const LOGF = process.argv[5] || ('p90_l0b_' + PORT + '.log');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const out = (line) => { fs.appendFileSync(LOGF, line + '\n'); };

out('[inst] start port=' + PORT + ' target=' + TARGET + ' budget=' + BUDGET + ' pid=' + process.pid);
let page = null;
try {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
  page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
} catch (e) { out('[inst] CDP list fail: ' + e.message); process.exit(4); }
if (!page) {
  const r = await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' }).catch(() => null);
  if (!r) { out('[inst] FAIL create tab'); process.exit(5); }
  const j = await r.json();
  page = { webSocketDebuggerUrl: j.webSocketDebuggerUrl, url: 'new-tab' };
}
out('[inst] page=' + page.url);
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise((res, rej) => { const i=++id; const t=setTimeout(()=>{ if(pending.has(i)){ pending.delete(i); rej(new Error('cdp-timeout ' + method)); } }, 25000); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception&&r.result.exceptionDetails.exception.description||r.result.exceptionDetails.text||'').slice(0,160); return r.result && r.result.result ? r.result.result.value : 'NULL'; };
await send('Runtime.enable'); await send('Page.enable');

const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
window.dcdAnim = { loadSpine:function(){return null;}, playSpine:function(){return null;}, stopSpine:function(){} };`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });

const t0 = Date.now();
const rel = () => ((Date.now() - t0) / 1000).toFixed(1) + 's';
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
let libOk = false;
for (let i = 0; i < 45; i++) {
  await sleep(1500);
  const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){ o = {}; }
  if (o.lib === 'object' && o.dev === true) { libOk = true; out('[' + rel() + '] p1-ready'); break; }
  if (i % 5 === 0) out('[' + rel() + '] p1-wait ' + s);
}
if (!libOk) { out('[inst] FAIL engine not ready'); process.exit(2); }

await evl(`(() => { try { const g = window.__nn_game; if (g && g.saveConfig) { g.saveConfig('mode','doudizhu'); g.saveConfig('forbid_videoAnimation', true); } if (window.lib && lib.config) lib.config.forbid_videoAnimation = true; } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_games','0'); localStorage.setItem('__nn_loop','1'); return 'ok'; })()`);
await send('Page.reload', {});
await sleep(1500);

const start = Date.now();
let lastGames = 0, lastDec = 0, stallT0 = 0, done = false;
out('[' + rel() + '] phase3 sampling start');
const deadline = start + BUDGET * 1000;
while (Date.now() < deadline && !done) {
  await sleep(1000);
  const s = await evl(`(() => { try {
    const o = { game: typeof window.game, players:(window.game&&game.players)?game.players.length:-1,
      me:(window.game&&game.me)?(game.me.name1||game.me.name||'?'):'-',
      ev:(typeof _status!=='undefined'&&_status.event&&_status.event.name)?_status.event.name:'?',
      auto:(typeof _status!=='undefined')?!!_status.auto:'?',
      over:(typeof _status!=='undefined')?!!_status.over:'?',
      games:+(localStorage.getItem('__nn_games')||0),
      dec:window.__NN?__NN.decisions:-1,
      lastDecAgo:(window.__NN&&__NN._lastDecisionAt)?Math.round((Date.now()-__NN._lastDecisionAt)/1000):-1 };
    return JSON.stringify(o);
  } catch(e){ return '{}'; } })()`);
  let o = {}; try { if (s && s.indexOf('EXC') !== 0) o = JSON.parse(s); } catch(e){ o = {}; }
  const games = o.games || 0, dec = o.dec || 0;
  const el = (Date.now() - start) / 1000;
  if (games > lastGames) { out('[' + rel() + '] **** game#' + games + ' (elapsed ' + el.toFixed(0) + 's) ****'); lastGames = games; stallT0 = 0; }
  if (dec > lastDec) { lastDec = dec; stallT0 = 0; }
  else if (!stallT0) stallT0 = el;
  if (games >= TARGET) { out('[' + rel() + '] PASS: ' + games + '/' + TARGET); done = true; break; }
  if (stallT0 && (el - stallT0) > 150) { out('[' + rel() + '] STALL-HARD: no progress 150s at ' + stallT0.toFixed(0) + 's (games=' + games + ' dec=' + dec + ')'); done = true; }
}
const el = (Date.now() - start) / 1000;
out('[inst-result] port=' + PORT + ' games=' + lastGames + '/' + TARGET + ' elapsed=' + el.toFixed(0) + 's gpm=' + (lastGames / (el / 60)).toFixed(2));
console.log('[inst-result] port=' + PORT + ' games=' + lastGames + ' gpm=' + (lastGames / (el / 60)).toFixed(2));
ws.close();