// P89 L0 最终驱动：headless 真引擎斗地主 2v1 自动循环 + 吞吐实测
// 关键：保留 AI优化 扩展（auto 选将/托管依赖它），bannedExtensions 只排除
// 劫持弹窗扩展（如真似幻/千幻聆音/十周年UI/祖安武将/全能搜索等）。
// 全程无鼠标点击：game.js 段内暴露 → 设 mode+directstart → reload 自动开局 →
// bot.js 托管循环 → 轮询局数统计吞吐。
const TARGET = parseInt(process.argv[2] || '10', 10);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
// 选 url 真正指向游戏页的 page（排除 edge://、sync-confirmation 等内置页）
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1 && t.url.indexOf('index.html') !== -1) ||
            list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
if (!page) { console.log('NO GAME PAGE', JSON.stringify(list.map(t=>t.url)).slice(0,300)); process.exit(1); }
console.log('[page]', page.url);
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,140)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,200)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
// game.js 用 bannedExtensions.contains(...)，原数组无该方法会抛 TypeError 破坏扩展加载
if (!window.bannedExtensions.contains) {
  window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
}
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
localStorage.setItem('noname_0.9_directstart','true');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });

// 进入 index.html 并等引擎
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);
console.log('[init]', await evl(`JSON.stringify({lib:typeof window.__nn_lib, winGame:typeof window.game, body:(document.body.innerText||'').slice(0,50)})`));

// 设置斗地主并 reload 触发 directstart 自动开局
await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) __nn_game.saveConfig('mode','doudizhu'); } catch(e){} return 'ok'; })()`);
await send('Page.reload', { ignoreCache: true });
await sleep(8000);

const t0 = Date.now();
let done = 0, lastDone = -1, lastMove = Date.now();
// 轮询：直到打完 TARGET 局（计数器存 localStorage）或超时
for (let i = 0; i < 400; i++) {
  await sleep(4000);
  const s = await evl(`(() => { try { const n = +(localStorage.getItem('noname_0.9_games')||0); return JSON.stringify({done:n, players:window.game&&game.players?game.players.length:0, body:(document.body.innerText||'').slice(0,40)}); } catch(e){ return '{}'; } })()`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  done = o.done || 0;
  if (done > lastDone) { lastDone = done; lastMove = Date.now(); }
  const el = (Date.now() - t0) / 1000;
  if (done >= TARGET) break;
  if (Date.now() - lastMove > 180000) { console.log('[STALL] 180s no progress at', done); break; }
  if (i % 5 === 0) console.log(`[t=${el.toFixed(0)}s] done=${done}/${TARGET} players=${o.players} body=${(o.body||'').slice(0,30)}`);
}
const el = (Date.now() - t0) / 1000;
const gpm = done / (el / 60);
console.log(`\n[l0-result] done=${done}/${TARGET} elapsed=${el.toFixed(0)}s gpm=${gpm.toFixed(2)}`);
console.log(`[l0-judge] ≥5局/分钟 → ${gpm >= 5 ? '达标' : '未达'}`);
console.log('\n=== console tail ==='); console.log(logs.slice(-20).join('\n') || '(none)');
ws.close();