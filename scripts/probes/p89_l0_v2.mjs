// P89 L0 完整驱动 v2：dev=true 让 window.game 保持 → bot.js NN.loop 全自动循环
// 流程：navigate index.html → 等引擎 → 设 mode=doudizhu + directstart + auto → reload →
//       引擎自动进斗地主 → bot.js(auto) 托管选将/打牌/续局 → 轮询局数
const TARGET = parseInt(process.argv[2] || '5', 10);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1) ||
            list.find(t => t.type === 'page' && t.url === 'about:blank');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,130)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,200)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e, aw=false) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,220); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname='';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');   // 禁全部扩展：防劫持+让引擎干净初始化
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);
console.log('[init]', await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev: (function(){ try { return window.__nn_lib.config.dev; } catch(e){ return '?'; } })(), body:(document.body&&document.body.innerText||'').slice(0,50)})`));

// 设斗地主 + directstart + 开 auto（正确入口）→ reload
await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) __nn_game.saveConfig('mode','doudizhu'); } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); return 'ok'; })()`);
await evl(`(() => { try { if (typeof _status!=='undefined') _status.auto = true; } catch(e){} return ''; })()`);
await send('Page.reload', { ignoreCache: true });
await sleep(10000);

const t0 = Date.now(); let lastDone = -1, lastMove = Date.now();
for (let i = 0; i < 300; i++) {
  await sleep(4000);
  // bot.js 就绪则 loop；auto 保持
  await evl(`(() => { try { if (typeof _status!=='undefined'&&!_status.auto && typeof ui!=='undefined'&&ui.click&&typeof ui.click.auto==='function') ui.click.auto(); } catch(e){} if (window.__NN && !window.__NN._loopStarted) { window.__NN._loopStarted = true; try { window.__NN.loop ? __NN.loop(${TARGET}) : 0; } catch(e){} } return ''; })()`);
  const s = await evl(`(() => { try {
    const n = +(localStorage.getItem('noname_0.9_games')||0);
    return JSON.stringify({done:n, nn:!!(window.__NN&&__NN.ready), nnLoop:!!(window.__NN&&window.__NN._loopStarted), players:(typeof game!=='undefined'&&game.players)?game.players.length:-1, ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', body:(document.body&&document.body.innerText||'').slice(0,40)});
  } catch(e){ return '{}'; } })()`);
  let o = {};
  try { if (s && s.indexOf('EXC') !== 0) o = JSON.parse(s); } catch(e){ o = {}; }
  const done = o.done || 0;
  if (done > lastDone) { lastDone = done; lastMove = Date.now(); }
  const el = ((Date.now() - t0) / 1000);
  if (done >= TARGET) { console.log('[DONE]', done, '局 at', el.toFixed(0)+'s'); break; }
  if (Date.now() - lastMove > 240000) { console.log('[STALL]'); break; }
  if (i % 4 === 0) console.log(`[t=${el.toFixed(0)}s] done=${done}/${TARGET} nn=${o.nn} ev=${o.ev} players=${o.players}`);
}
const el = ((Date.now() - t0) / 1000);
const gpm = (lastDone || 0) / (el / 60);
console.log(`\n[l0-result] done=${lastDone}/${TARGET} elapsed=${el.toFixed(0)}s gpm=${gpm.toFixed(2)}`);
console.log(`[l0-judge] ≥5局/分钟 → ${gpm >= 5 ? '达标' : '未达'}`);
console.log('\n=== console tail ==='); console.log(logs.slice(-20).join('\n') || '(none)');
ws.close();