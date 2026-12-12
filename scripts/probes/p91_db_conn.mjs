// p91_db_conn.mjs —— 诊断：引擎 connect 流程实况（ws 状态 / roomlist / connectMode / console）
const PORT = process.argv[2] || '9244';
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) { console.log('NO page on', PORT); process.exit(1); }
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const logs = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + m.params.args.map(a => a.value ?? a.description ?? '').join(' ').slice(0, 200)); if (m.method === 'Runtime.exceptionThrown') logs.push('[EXC] ' + (m.params.exceptionDetails.exception && m.params.exceptionDetails.exception.description || m.params.exceptionDetails.text || '').slice(0, 240)); });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text).slice(0, 180); return r.result && r.result.result ? r.result.result.value : '??'; };
  await send('Runtime.enable').catch(() => {});
  // 页面侧观察函数（一次注入免转义）
  const inject = `window.__q = function(){ try {
    return JSON.stringify({ ws: game.ws ? ('st=' + game.ws.readyState + ' url=' + String(game.ws.url)) : 'NO-WS', online: !!game.online, cm: !!(typeof _status !== 'undefined' && _status.connectMode), wsid: game.wsid || '-', key: typeof game.onlineKey });
  } catch(e){ return 'QERR ' + e.message; } };`;
  await evl(inject);
  console.log('before:', await evl('window.__q()'));
  console.log('onlineKey:', await evl('String(window.game && game.onlineKey || "undefined")'));
  console.log('connect:', await evl('(function(){try{game.connect("127.0.0.1");return "ok";}catch(e){return "ERR "+e.message;}})()'));
  const t0 = Date.now();
  while (Date.now() - t0 < 5000) {
    await sleep(400);
    console.log('[' + ((Date.now() - t0) / 1000).toFixed(1) + 's] ' + (await evl('window.__q()')));
  }
  console.log('--- console tail (' + logs.length + ' lines) ---');
  console.log(logs.slice(-18).join('\n') || '(none)');
  ws.close();
})();