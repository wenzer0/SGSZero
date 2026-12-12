// P89 boot 验证：__nn_boot 钩子——闭包内接管托管（auto+点托管按钮）→ 选将自动完成 → 进对局
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,150)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,180)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const BOOT = `
window.__nn_boot = function () {
  try {
    var l = window.__nn_lib, g = window.__nn_game, u = window.__nn_ui, s = window.__nn_status;
    if (!l || !g) return;
    try { l.config.game_speed='vvfast'; l.config.animation=false; l.config.low_performance=true; } catch(e){}
    var tick = function () {
      try {
        s = window.__nn_status;
        if (s && !s.auto) s.auto = true;
        if (u && u.click && typeof u.click.auto === 'function') { try { u.click.auto(); } catch(e){} }
        else if (u && u.auto && typeof u.auto.click === 'function') { try { u.auto.click(); } catch(e){} }
      } catch(e) {}
    };
    tick();
    setInterval(tick, 400);
  } catch(e) {}
};
`;

const PRE = `window.__dirname = '';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
${BOOT}
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(8000);

// 轮询 120s：期待选将 → 发牌 → 出牌阶段（body 出现「回合」「剩牌」「杀/闪/桃」或 players>0）
for (let i = 0; i < 60; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({game:typeof window.game, nnGame:typeof window.__nn_game, players:window.__nn_game&&__nn_game.players?__nn_game.players.length:-1, body:(document.body.innerText||'').slice(0,70)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  const txt = o.body || '';
  const inGame = o.nnGame==='object' && o.players > 0 && txt.indexOf('选择角色') === -1;
  if (inGame) { console.log('[<<< 对局中] t='+i*2+'s', s); break; }
  if (i % 5 === 0) console.log('[t='+i*2+'s]', s);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-25).join('\n') || '(none)');
ws.close();