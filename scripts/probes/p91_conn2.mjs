// p91_conn2.mjs —— connect 后毫秒级观测 ws 生命周期
const PORT = process.argv[2] || '9241';
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
  const page = list.find(t => t.type === 'page' && (t.url === '' || t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  if (!page) { console.log('NO page on', PORT, JSON.stringify(list.map(t => t.url))); process.exit(1); }
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const logs = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push(m.params.args.map(a => a.value ?? a.description ?? '').join(' ').slice(0, 180)); });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2500); // 热身：首条 CDP 调用避开通话窗口
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 120); return r.result && r.result.result ? r.result.result.value : '??'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.enable').catch(() => {});
  // 导航（PRE 已服务端内联于 index.html）
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
  let ok = false;
  for (let i = 0; i < 60; i++) { await sleep(1500); const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib,dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(),g:typeof window.game})`); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.lib === 'object' && o.dev === true) { ok = true; break; } }
  console.log('[conn2] ready:', ok);
  if (!ok) process.exit(2);
  // 浏览器侧原生 ws 事件捕获（绕过引擎处理器）：game.ws 创建后挂监听
  const hook = `(function(){ var _c = window.game.connect; window.game.connect = function(ip, cb){ var r = _c.call(this, ip, cb); setTimeout(function(){ try { if (window.game.ws) { var w = window.game.ws; window.__wso = {url:String(w.url), st:w.readyState}; w.addEventListener('open', function(){ window.__wso.st=w.readyState; window.__wso.openAt=Date.now(); }); w.addEventListener('message', function(e){ window.__wso.lastMsg=String(e.data).slice(0,120); }); w.addEventListener('error', function(e){ window.__wso.err=true; }); w.addEventListener('close', function(){ window.__wso.closedAt=Date.now(); }); } } catch(err){ window.__wso={hookErr:String(err)}; } }, 0); return r; }; return 'hooked'; })()`;
  console.log('[conn2] hook:', await evl(hook));
  console.log('[conn2] connect:', await evl(`(function(){try{game.connect('127.0.0.1');return 'ok';}catch(e){return 'ERR '+e.message}})()`));
  const t0 = Date.now();
  for (let i = 0; i < 12; i++) {
    await sleep(500);
    const s = await evl(`JSON.stringify({wso:window.__wso||null, online:!!game.online, cm:!!(typeof _status!=='undefined'&&_status.connectMode), ok:typeof game.onlineKey})`);
    console.log('[' + ((Date.now() - t0) / 1000).toFixed(1) + 's]', s);
  }
  console.log('--- console tail ---');
  console.log(logs.slice(-14).join('\n') || '(none)');
  ws.close();
})();