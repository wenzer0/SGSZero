// P89 L0 吞吐驱动：CDP headless + 加速，连跑 N 局测局/分钟
// 用法: node bot/p89_l0.mjs [--games 100] [--mode single|doudizhu]
// 全程命令行，无鼠标点击；复用页面内 bot.js 的 NN 循环做托管+重开。
import { parseArgs } from 'node:util';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const opts = parseArgs({ options: { games: { type: 'string', default: '100' }, mode: { type: 'string', default: 'single' }, warmup: { type: 'string', default: '2' } } });
const TARGET = parseInt(opts.values.games, 10);
const MODE = opts.values.mode;
const WARMUP = parseInt(opts.values.warmup, 10);

// 定位页面
let list = [];
for (let i = 0; i < 15; i++) {
  try { list = await (await fetch('http://127.0.0.1:9222/json')).json(); if (list.find(t => t.type === 'page')) break; } catch (e) {}
  await sleep(1000);
}
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
console.log('[l0] page', page.url);

const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map();
const logs = [];
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.consoleAPICalled') {
    logs.push('[' + m.params.type + '] ' + (m.params.args||[]).map(a=>a.value??a.description??'').join(' ').slice(0,160));
  }
});
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true }); return r.result && r.result.result ? r.result.result.value : null; };
await send('Runtime.enable'); await send('Page.enable');

// 1) 注入 localStorage 配置（禁将池先留空验证、非喵设置 noname_inited 触发加载链 + isPcApp）
const initCfg = `(() => {
  try { localStorage.setItem('noname_inited', 'nodejs'); } catch(e){}
  try { sessionStorage.setItem('Helasisy_isWindow', '1'); } catch(e){}
  try { localStorage.setItem('liulikillVersion', '5.5'); } catch(e){}
  return 'cfg-set';
})()`;
console.log('[l0] inject cfg:', await evl(initCfg));

// 2) 强制 reload（触发 redirect.js → update/config/package/game 加载链）
await send('Page.reload', { ignoreCache: true });
await sleep(3000);

// 3) 等游戏核心就绪（game/lib 出现，最久 120s）
let ready = false;
for (let i = 0; i < 120; i++) {
  const s = await evl(`JSON.stringify({game:typeof window.game, lib:typeof window.lib, players:window.game&&window.game.players?window.game.players.length:-1, nn:typeof window.__NN})`);
  try { const o = JSON.parse(s); if (o.game === 'object' && o.lib === 'object') { ready = true; console.log('[l0] engine ready', s); break; } } catch(e){}
  if (i % 15 === 0) console.log('[l0] wait', i + 's', s);
  await sleep(1000);
}
if (!ready) { console.log('[l0] ENGINE NOT READY — abort'); console.log(logs.slice(-20).join('\n')); process.exit(2); }

// 4) 注入加速 + 设置模式 + 禁将池（标准 33 将：用白名单禁法，先保留全部以便验证吞吐；
//    模式按参数切换后走 directstart 免菜单开局）
const accel = `(() => {
  try { lib.config.game_speed='vvfast'; } catch(e){}
  try { lib.config.animation=false; } catch(e){}
  try { lib.config.low_performance=true; } catch(e){}
  try { game.saveConfig('game_speed','vvfast'); game.saveConfig('animation',false); } catch(e){}
  try { game.saveConfig('mode', '${MODE}'); } catch(e){}
  try { localStorage.setItem(lib.configprefix + 'directstart', 'true'); } catch(e){}
  try { if (window.__NN && __NN.fast) { __NN.fast(); } } catch(e){}
  return 'accel:' + JSON.stringify({speed: lib.config.game_speed, anim: lib.config.animation, mode: lib.config.mode});
})()`;
console.log('[l0] accel:', await evl(accel));

// 5) 等 bot.js NN ready（自动循环接管）
let nnReady = false;
for (let i = 0; i < 120; i++) {
  const s = await evl(`JSON.stringify({nnReady: !!(window.__NN&&__NN.ready), loopOn: (()=>{try{return localStorage.getItem(lib.configprefix+'loop')==='1'}catch(e){return false}})()})`);
  try { const o = JSON.parse(s); if (o.nnReady) { nnReady = true; console.log('[l0] NN ready', s); break; } } catch(e){}
  if (i % 15 === 0) console.log('[l0] nn-wait', i + 's', s);
  await sleep(1000);
}

// 6) 启动循环（target = TARGET 局），轮询进度
console.log('[l0] NN ready =', nnReady, '——启动', TARGET, '局');
await evl(`(() => { try { if (window.__NN && __NN.loop) __NN.loop(${TARGET}); return 'loop-started'; } catch(e){ return 'loop-err:'+e.message; } })()`);

const t0 = Date.now();
let lastDone = 0, stallSec = 0, lastMove = Date.now();
let done = 0;
while (Date.now() - t0 < 20 * 60 * 1000) {  // 上限 20 分钟
  await sleep(5000);
  const s = await evl(`(() => { try { const n = +localStorage.getItem(lib.configprefix+'games')||0; return JSON.stringify({done:n, dec: window.__NN?__NN.decisions:0}); } catch(e){ return JSON.stringify({done:0,dec:0}); } })()`);
  let o = { done: lastDone, dec: 0 };
  try { o = JSON.parse(s); } catch(e){}
  done = o.done;
  if (done > lastDone) { lastDone = done; lastMove = Date.now(); }
  const el = (Date.now() - t0) / 1000;
  if (done >= TARGET) break;
  // 卡死检测：120 秒无进度
  if (Date.now() - lastMove > 120000) { console.log('[l0] STALL 120s at', done, '局'); break; }
  if (done % 10 === 0 && done !== lastDone) console.log(`[l0] ${done}/${TARGET} 局  elapsed=${el.toFixed(0)}s`);
}
const elapsedSec = (Date.now() - t0) / 1000;
const gpm = done / (elapsedSec / 60);
console.log('\n[l0] 结果: done=' + done + '/' + TARGET + ' 耗时=' + elapsedSec.toFixed(0) + 's 吞吐=' + gpm.toFixed(2) + '局/分钟');
console.log('[l0] 判据: ≥5局/分钟 →', gpm >= 5 ? '达标' : '未达');
console.log('[l0] console tail:'); console.log(logs.slice(-25).join('\n') || '(none)');
ws.close();