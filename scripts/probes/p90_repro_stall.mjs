// p90_repro_stall.mjs —— 件1 逆复现：僵尸 tab 上 CDP evaluate 是否排队/超时
// 用法: node p90_repro_stall.mjs <PORT> [nRuns]
// 测量：连端口 → 连续 nRuns 次 evaluate（读决策活跃度）→ 报每次响应 ms
// 判定：单次 >8s = busy；>20s 或超时 = 僵尸复现（列表页无响应）
const PORT = parseInt(process.argv[2] || '9222', 10);
const NRUNS = parseInt(process.argv[3] || '5', 10);
const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  let list;
  try { list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json(); }
  catch (e) { console.log('[repro] CDP list FAIL:', e.message); process.exit(4); }
  const page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  if (!page) { console.log('[repro] no page on', PORT, list.map(t=>t.type+':'+t.url.slice(0,40)).join(' | ') || '(empty)'); process.exit(5); }
  console.log('[repro] page:', page.url);
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('CDP-25s-TIMEOUT ' + method)); } }, 25000); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evlTimed = async (label, expression) => {
    const t0 = Date.now();
    try {
      const r = await send('Runtime.evaluate', { expression, returnByValue: true });
      const dt = Date.now() - t0;
      const v = r.result && r.result.result ? r.result.result.value : 'NULL';
      console.log(`[repro] ${label}: ${dt}ms  ${String(v).slice(0, 90)}`);
      return { dt, v, err: null };
    } catch (e) {
      const dt = Date.now() - t0;
      console.log(`[repro] ${label}: ${dt}ms  ERROR ${e.message}`);
      return { dt, v: null, err: e.message };
    }
  };
  await send('Runtime.enable').catch(() => {});
  // 第一轮：页面存活度（决策是否还在动）
  const a = await evlTimed('alive0', `(() => { try { const d = window.__NN; return JSON.stringify({dec:d?d.decisions:-1, lastDecAgo:d&&d._lastDecisionAt?Math.round((Date.now()-d._lastDecisionAt)/1000):-1, ev:(typeof _status!=='undefined'&&_status.event&&_status.event.name)?_status.event.name:'?', over:(typeof _status!=='undefined')?!!_status.over:'?'}); } catch(e){ return 'ERR '+e.message; } })()`);
  for (let i = 0; i < NRUNS; i++) {
    const r = await evlTimed(`eval${i + 1}`, `(() => { try { const d = window.__NN; return JSON.stringify({dec:d?d.decisions:-1, lastDecAgo:d&&d._lastDecisionAt?Math.round((Date.now()-d._lastDecisionAt)/1000):-1}); } catch(e){ return 'ERR '+e.message; } })()`);
    if (r.err) { console.log('[repro] STALL REPRODUCED on run', i + 1); break; }
    await sleep(500);
  }
  ws.close();
  console.log('[repro] done');
})();