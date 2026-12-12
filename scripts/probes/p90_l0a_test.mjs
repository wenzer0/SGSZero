// P90 件1 L0-A：headless 连续 ≥5 局不崩 —— 确定性证据采集
import fs from 'node:fs';
// 修复点（相对 p89_l0_final）：
//   1) Page.reload 不带 ignoreCache（no-store 下无差别，但去掉语义干扰）
//   2) 外部不再调 ui.click.auto() toggle（bot.js ensureAuto 500ms 自管，外部 toggle 会竞争）
//   3) PRE 注入 dcdAnim noop 占位 + saveConfig('forbid_videoAnimation',true)
//      → playAnimation() 开头直接 return，杜绝 ReferenceError 刷屏
//   4) 全量采样写文件（不 tail），控制台只打关键节点
// 用法：node p90_l0a_test.mjs [目标局数] [秒数上限] [日志文件]
const TARGET = parseInt(process.argv[2] || '10', 10);
const BUDGET = parseInt(process.argv[3] || '780', 10);
const LOGF = process.argv[4] || 'p90_l0a_run.log';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const out = (line) => { fs.appendFileSync(LOGF, line + '\n'); };

const list = await (await fetch('http://127.0.0.1:9222/json')).json();
let page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
if (!page) {
  const r = await fetch('http://127.0.0.1:9222/json/new?about:blank', { method: 'PUT' });
  const j = await r.json();
  page = { webSocketDebuggerUrl: j.webSocketDebuggerUrl, url: 'new-tab' };
}
out('[start] page=' + page.url + ' target=' + TARGET + ' budget=' + BUDGET);
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise((res, rej) => {
  const i=++id;
  const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('cdp-timeout ' + method)); } }, 25000);
  pending.set(i, (m) => { clearTimeout(t); res(m); });
  ws.send(JSON.stringify({id:i,method,params}));
});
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
// dcdAnim noop 占位：十周年UI 扩展被禁后仍被 game.js playAnimation() 引用，先垫上
window.dcdAnim = { loadSpine:function(){return null;}, playSpine:function(){return null;}, stopSpine:function(){} };`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });

const t0 = Date.now();
const rel = () => ((Date.now() - t0) / 1000).toFixed(1) + 's';

out('[' + rel() + '] phase1 navigate index.html');
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
let libOk = false;
for (let i = 0; i < 45; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game, body:(document.body&&document.body.innerText||'').slice(0,24)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){ o = {}; }
  if (o.lib === 'object' && o.dev === true) { libOk = true; out('[' + rel() + '] p1-ready ' + s); break; }
  if (i % 5 === 0) out('[' + rel() + '] p1-wait ' + s);
}
if (!libOk) { out('[FAIL] engine not ready'); process.exit(2); }

out('[' + rel() + '] phase2 set doudizhu+directstart+forbid_videoAnimation, reload');
await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) { __nn_game.saveConfig('mode','doudizhu'); __nn_game.saveConfig('forbid_videoAnimation', true); } if (window.lib && lib.config) lib.config.forbid_videoAnimation = true; } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_games','0'); localStorage.setItem('__nn_loop','1'); return 'ok'; })()`);
await send('Page.reload', {});
await sleep(1500);

const start = Date.now();
let lastGames = 0, lastDec = 0, prevGameT = 0, prevGameT0 = 0;
let stallSince = 0; // games/dec 停滞起算
out('[' + rel() + '] phase3 sampling (1s) start');
const deadline = start + BUDGET * 1000;
let done = false;
while (Date.now() < deadline && !done) {
  await sleep(1000);
  const s = await evl(`(() => { try {
    const o = {
      ds: document.readyState,
      game: typeof window.game,
      players: (window.game&&game.players)?game.players.length:-1,
      me: (window.game&&game.me)?(game.me.name1||game.me.name||'?'):'-',
      round: (window.game&&typeof game.roundNumber==='number')?game.roundNumber:-1,
      phase: (window.game&&typeof game.phaseNumber==='number')?game.phaseNumber:-1,
      ev: (typeof _status!=='undefined'&&_status.event&&_status.event.name)?_status.event.name:'?',
      auto: (typeof _status!=='undefined')?!!_status.auto:'?',
      over: (typeof _status!=='undefined')?!!_status.over:'?',
      games: +(localStorage.getItem('__nn_games')||0),
      nn: !!(window.__NN&&__NN.ready),
      dec: window.__NN?__NN.decisions:-1,
      lastDecAgo: (window.__NN&&__NN._lastDecisionAt)?Math.round((Date.now()-__NN._lastDecisionAt)/1000):-1,
      forvid: (window.__nn_lib&&__nn_lib.config)?__nn_lib.config.forbid_videoAnimation:'?',
      body: (document.body&&document.body.innerText||'').replace(/\\s+/g,'').slice(0,16)
    };
    return JSON.stringify(o);
  } catch(e){ return '{}'; } })()`);
  let o = {}; try { if (s && s.indexOf('EXC') !== 0) o = JSON.parse(s); } catch(e){ o = {}; }
  const games = o.games || 0, dec = o.dec || 0;
  const el = (Date.now() - start) / 1000;
  if (games > lastGames) {
    const span = lastGames === 0 ? (el - 0) : (el - (prevGameT));
    out('[' + rel() + '] **** game#' + games + ' completed  (since prev: ' + span.toFixed(0) + 's, total elapsed ' + el.toFixed(0) + 's) ****');
    prevGameT = el;
    lastGames = games;
    stallSince = 0;
  }
  if (dec > lastDec) { lastDec = dec; stallSince = 0; }
  else { stallSince = stallSince || el; }
  // 每 30s 写一行全量状态
  if (Math.floor(el) % 30 === 0) {
    out('[' + rel() + '] ' + JSON.stringify(o));
  }
  if (games >= TARGET) { out('[' + rel() + '] PASS: completed ' + games + '/ ' + TARGET); done = true; break; }
  if (stallSince && (el - stallSince) > 150) { out('[' + rel() + '] STALL-HARD: no progress for 150s from ' + stallSince.toFixed(0) + 's (games=' + games + ' dec=' + dec + ')'); done = true; }
}
const el = (Date.now() - start) / 1000;
out('\\n[l0a-result] elapsed=' + el.toFixed(0) + 's games=' + lastGames + '/' + TARGET + ' decisions=' + lastDec + ' gpm=' + (lastGames / (el / 60)).toFixed(2));
out('[l0a-judge] headless 连续 >=5 局不崩 → ' + (lastGames >= 5 ? '通过' : '未过'));
console.log('[l0a-result] games=' + lastGames + '/(target ' + TARGET + ') elapsed=' + el.toFixed(0) + 's gpm=' + (lastGames / (el / 60)).toFixed(2));
ws.close();