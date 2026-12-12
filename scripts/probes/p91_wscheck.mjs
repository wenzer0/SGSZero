// p91_wscheck.mjs —— 对照：原始 WebSocket vs game.connect（同一页面）
// 区分浏览器层(ws 可达) / 引擎层(game.connect 路径) 的断点
const PORT = process.argv[2] || '9241';
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
  const page = list.find(t => t.type === 'page' && (t.url === '' || t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  if (!page) { console.log('NO page', JSON.stringify(list.map(t => t.url))); process.exit(1); }
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2500);
  const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { for (let k = 0; k < 4; k++) { try { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text).slice(0, 160); return r.result && r.result.result ? r.result.result.value : '??'; } catch (err) { await sleep(1500 + k * 500); } } return 'FAIL-EVL'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.enable').catch(() => {});
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' }).catch(e => console.log('nav-warn', e.message));
  let ok = false;
  for (let i = 0; i < 50; i++) { await sleep(1500); const s = await evl('JSON.stringify({l:typeof window.__nn_lib,d:(function(){try{return window.__nn_lib?__nn_lib.config.dev:\'?\'}catch(e){return \'ERR\'}})()})'); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.l === 'object' && o.d === true) { ok = true; break; } }
  console.log('ready:', ok);
  if (!ok) process.exit(2);

  // A. 原始 WebSocket 直接建连
  const raw = await evl(`(async () => { try {
    const r = { st0: null, st2: null, msg: null, err: false };
    const w = new WebSocket('ws://127.0.0.1:8080');
    r.st0 = w.readyState;
    w.onopen = () => { r.st2 = w.readyState; };
    w.onmessage = (e) => { r.msg = String(e.data).slice(0, 60); };
    w.onerror = () => { r.err = true; };
    await new Promise(res => setTimeout(res, 2000));
    return JSON.stringify(r);
  } catch (e) { return 'EXC ' + e.message; } })()`);
  console.log('A. raw WebSocket:', raw);

  // B. game.connect
  const gc = await evl(`(async () => { try {
    const out = { called: null, ws0: null, online0: null, ws2: null, online2: null, cm2: null };
    try { game.connect('127.0.0.1'); out.called = 'ok'; } catch (e) { out.called = 'ERR ' + e.message; }
    out.ws0 = game.ws ? ('st=' + game.ws.readyState + ' url=' + String(game.ws.url)) : 'NO-WS';
    out.online0 = !!game.online;
    await new Promise(res => setTimeout(res, 2000));
    out.ws2 = game.ws ? ('st=' + game.ws.readyState + ' url=' + String(game.ws.url)) : 'NO-WS';
    out.online2 = !!game.online;
    out.cm2 = !!(typeof _status !== 'undefined' && _status.connectMode);
    return JSON.stringify(out);
  } catch (e) { return 'EXC ' + e.message; } })()`);
  console.log('B. game.connect:', gc);
  ws.close();
  console.log('wscheck-done');
})();