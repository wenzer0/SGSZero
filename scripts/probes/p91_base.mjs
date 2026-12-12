// p91_base.mjs —— 客户端基座健康：导航→ready→URL/状态 逐步确认，循环 report
const PORT = process.argv[2] || '9241';
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  let list;
  try { list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json(); }
  catch (e) { console.log('FAIL json:', e.message); process.exit(1); }
  const pages = list.filter(t => t.type === 'page');
  console.log('pages:', JSON.stringify(pages.map(p => p.url)));
  const page = pages.find(p => p.url === '' || p.url === 'about:blank' || p.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) { console.log('NO usable page'); process.exit(1); }
  console.log('using page url=«' + page.url + '»');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  console.log('ws-open');
  const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 100); return r.result && r.result.result ? r.result.result.value : '??'; };
  await send('Runtime.enable').catch(e => console.log('enable-err', e.message));
  await send('Page.enable').catch(() => {});
  console.log('readyState:', await evl('document.readyState').catch(e => 'ERR ' + e.message));
  console.log('navigate...');
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' }).catch(e => console.log('nav-err', e.message));
  for (let i = 0; i < 30; i++) {
    await sleep(1500);
    const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib,dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(),u:location.href})`).catch(e => 'GRR ' + e.message);
    console.log('[' + i + ']', s);
    let o = {}; try { o = JSON.parse(s); } catch (e) {}
    if (o.lib === 'object' && o.dev === true) { console.log('READY'); break; }
  }
  ws.close();
  console.log('base-done');
})();