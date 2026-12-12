// P89 最终 boot 验证：暴露全局→bot.js 接管→directstart 自动开局→连跑 N 局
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
    // 全局暴露：让 bot.js 的 ready 检测成立（它查 window.game && lib && lib.element.player）
    window.game = window.__nn_game;
    window.lib  = window.__nn_lib;
    window.ui   = window.__nn_ui;
    window.get  = window.__nn_get;
    window._status = window.__nn_status;
    // 加速
    try { lib.config.game_speed='vvfast'; lib.config.animation=false; lib.config.low_performance=true; } catch(e){}
    // 托管：持续点 auto（选将/出牌全自动）
    var tick = function () {
      try {
        if (window._status && !window._status.auto) window._status.auto = true;
        if (window.ui && window.ui.click && typeof window.ui.click.auto === 'function') { try { window.ui.click.auto(); } catch(e){} }
        else if (window.ui && window.ui.auto && typeof window.ui.auto.click === 'function') { try { window.ui.auto.click(); } catch(e){} }
        // bot 就绪则启动循环
        if (window.__NN && !window.__NN._bootTried) { window.__NN._bootTried = true; try { window.__NN.loop ? __NN.loop(20) : 0; } catch(e){} }
      } catch(e) {}
    };
    tick();
    if (!window.__nn_tickStarted) { window.__nn_tickStarted = true; setInterval(tick, 400); }
  } catch(e) {}
};
`;

const PRE = `window.__dirname = '';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
localStorage.setItem('noname_0.9_directstart','true');
window.alert=function(){}; window.confirm=function(){return true;};
${BOOT}
`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(8000);

// 初始化后确保 mode=doudizhu 写入，然后 reload 触发 directstart 自动开局
await evl(`(() => { try { if (window.__nn_game && window.__nn_game.saveConfig) window.__nn_game.saveConfig('mode','doudizhu'); } catch(e){} return 'mode-set'; })()`);
await send('Page.reload', { ignoreCache: true });
await sleep(6000);

for (let i = 0; i < 70; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({game:typeof window.game, players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  const txt = o.body || '';
  if (o.players > 0 && txt.indexOf('选择角色') === -1) { console.log('[<<< 对局中] t='+i*2+'s', s); break; }
  if (i % 5 === 0) console.log('[t='+i*2+'s]', s);
}
console.log('\n=== console tail ===');
console.log(logs.slice(-25).join('\n') || '(none)');
ws.close();