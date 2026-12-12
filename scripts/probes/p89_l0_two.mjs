// P89 L0 两阶段驱动（对标 clean2 成功基线）：
// 阶段1：pre-inject 仅设 __dirname/disable_extension/etc（无 directstart）→ navigate index.html → 引擎到主菜单
// 阶段2：setMode(doudizhu) + directstart → reload → 自动进斗地主对局（AI优化扩展随 disable_extension 一并禁用，
//        但无名杀内置 AI 也能全托管——先验证引擎自动对局与吞吐，规则 AI 基线后单独接回扩展）
const TARGET = parseInt(process.argv[2] || '5', 10);
const MAX_WAIT_S = parseInt(process.argv[3] || '400', 10);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1) ||
            list.find(t => t.type === 'page' && t.url === 'about:blank') ||
            list.find(t => t.type === 'page' && t.url.indexOf('http') === 0);
if (!page) { console.log('NO PAGE', JSON.stringify(list.map(t=>t.url)).slice(0,200)); process.exit(1); }
console.log('[page]', page.url);
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,130)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,180)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (e, aw=false) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,220); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const BANNED = [];
const PRE = `window.__dirname='';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');   // 禁用全部扩展（含AI优化）→ 用内置AI验证对局
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
console.log('[phase1] navigate index.html');
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);
console.log('[phase1]', await evl(`JSON.stringify({lib:typeof window.__nn_lib, game:typeof window.__nn_game, body:(document.body&&document.body.innerText||'').slice(0,50)})`));

// phase2: set mode + directstart
await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) __nn_game.saveConfig('mode','doudizhu'); } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); return 'ok'; })()`);
// phase2 pre-open: 先开托管再 reload（选将事件一创建就 auto）
await evl(`(() => { try { if (typeof _status !== 'undefined') _status.auto = true; } catch(e){} try { if (typeof ui !== 'undefined' && ui.click && ui.click.auto) ui.click.auto(); } catch(e){} return 'pre-auto'; })()`);
await send('Page.reload', { ignoreCache: true });
await sleep(8000);

// 持续点托管按钮（ui.click.auto）驱动内置 AI 选将+打牌
const autoTick = `(() => { try {
  if (typeof ui !== 'undefined' && ui.click && typeof ui.click.auto === 'function') { ui.click.auto(); }
  else if (typeof _status !== 'undefined') { _status.auto = true; }
  return 'tick';
} catch(e){ return 'ERR '+e.message; } })()`;

const t0 = Date.now(); let lastMove = Date.now(), lastDone = -1;
  const loopMax = Math.min(MAX_WAIT_S * 250, 1200);  // 4s/轮 → 秒数*0.25
  for (let i = 0; i < loopMax; i++) {
  await sleep(4000);
  await evl(autoTick);
  const s = await evl(`(() => { try {
    const n = +(localStorage.getItem('noname_0.9_games')||0);
    const p = (window.__nn_game && __nn_game.players) ? __nn_game.players.length : -1;
    return JSON.stringify({done:n, players:p, body:(document.body&&document.body.innerText||'').slice(0,45)});
  } catch(e){ return '{}'; } })()`);
  let o = {}; try { o = (s && s.indexOf('EXC') !== 0) ? JSON.parse(s) : {}; } catch(e){ o = {}; }
  const done = o.done || 0;
  if (done > lastDone) { lastDone = done; lastMove = Date.now(); }
  const el = ((Date.now() - t0) / 1000);
  if (done >= TARGET) { console.log('[DONE]', done, '局 at', el.toFixed(0)+'s'); break; }
  if (Date.now() - lastMove > 180000) { console.log('[STALL]'); break; }
  if (i % 5 === 0) console.log(`[t=${el.toFixed(0)}s] done=${done}/${TARGET} players=${o.players} body=${(o.body||'').slice(0,30)}`);
}
const el = ((Date.now() - t0) / 1000);
const gpm = (lastDone || 0) / (el / 60);
console.log(`\n[l0-result] done=${lastDone}/${TARGET} elapsed=${el.toFixed(0)}s gpm=${gpm.toFixed(2)}`);
console.log(`[l0-judge] ≥5局/分钟 → ${gpm >= 5 ? '达标' : '未达'}`);
console.log('\n=== console tail ==='); console.log(logs.slice(-20).join('\n') || '(none)');
ws.close();