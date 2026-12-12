// p91_busy.mjs —— 1) 页面事件循环 tick 检测 2) 手动 ws 链路（绕过 game.connect UI 流程）
const PORT = process.argv[2] || '9241';
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
  const page = list.find(t => t.type === 'page' && (t.url === '' || t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2500);
  const send = (method, params = {}, ms = 20000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { for (let k = 0; k < 4; k++) { try { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text).slice(0, 150); return r.result && r.result.result ? r.result.result.value : 'EMPTY'; } catch (err) { await sleep(1000 + k * 500); } } return 'FAIL-EVL'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.enable').catch(() => {});
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html?nobot=1' }).catch(() => {});
  let ok = false;
  for (let i = 0; i < 50; i++) { await sleep(1500); const s = await evl('JSON.stringify({l:typeof window.__nn_lib,d:(function(){try{return window.__nn_lib?__nn_lib.config.dev:\'?\'}catch(e){return \'ERR\'}})()})'); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.l === 'object' && o.d === true) { ok = true; break; } }
  console.log('ready:', ok);
  if (!ok) process.exit(2);

  // 1) 事件循环 tick：两次 performance.now 间隔 600ms，看实际延迟
  const t1 = await evl('(function(){ try { var a = performance.now(); var t0 = Date.now(); var spin = 0; while (Date.now() - t0 < 600) { spin++; } return JSON.stringify({wall: (performance.now() - a).toFixed(0), spin: spin}); } catch(e){ return "ERR " + e.message; } })()');
  console.log('1) sync spin 600ms wall:', t1);
  const t2 = await evl(`(async function(){ try { var t0 = Date.now(); await new Promise(r => setTimeout(r, 600)); return JSON.stringify({wall: Date.now() - t0}); } catch(e){ return "ERR " + e.message; } })()`);
  console.log('2) setTimeout 600ms wall:', t2);
  // 2b) 无 awaitPromise 的两步标记测试：区分 setTimeout 真不触发 vs CDP awaitPromise 不回传
  console.log('2b) arm:', await evl(`(function(){ window.__t2 = null; setTimeout(function(){ window.__t2 = Date.now(); }, 400); return 'armed'; })()`));
  await sleep(900);
  console.log('2b) probe:', await evl(`JSON.stringify({t2: window.__t2, now: Date.now()})`));
  console.log('2b) visibility:', await evl(`JSON.stringify({vis: document.visibilityState, hidden: document.hidden})`));

  // 3) 手动 ws 链路（绕过 game.connect 前置检查与 UI）
  const manual = await evl(`(async function(){ try {
    if (game.ws) { try { game.ws._nocallback = true; game.ws.close(); } catch(e){} delete game.ws; }
    var w = new WebSocket('ws://127.0.0.1:8080');
    game.ws = w;
    w.onopen = lib.element.ws.onopen;
    w.onmessage = lib.element.ws.onmessage;
    w.onerror = lib.element.ws.onerror;
    w.onclose = lib.element.ws.onclose;
    var out = { st0: w.readyState };
    await new Promise(r => setTimeout(r, 2500));
    out.st = w.readyState;
    out.online = !!game.online;
    out.cm = !!(typeof _status !== 'undefined' && _status.connectMode);
    out.wsid = game.wsid || null;
    return JSON.stringify(out);
  } catch(e){ return 'EXC ' + e.message; } })()`);
  console.log('3) manual ws:', manual);
  const check = await evl('JSON.stringify({online:!!game.online, cm:!!(typeof _status!==\'undefined\'&&_status.connectMode), wsid:game.wsid||null})');
  console.log('4) after:', check);
  ws.close();
  console.log('busy-done');
})();