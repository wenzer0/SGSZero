// p91_wstest.mjs —— 最小 ws 握手验证：单客户端 connect 后立即观察 readyState/协议/消息
const PORT = process.argv[2] || '9241';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
window.dcdAnim = { loadSpine:function(){return null;}, playSpine:function(){return null;}, stopSpine:function(){} };`;

(async () => {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json`)).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const logs = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('[' + m.params.type + '] ' + m.params.args.map(a => a.value ?? a.description ?? '').join(' ').slice(0, 140)); if (m.method === 'Runtime.exceptionThrown') logs.push('[EXC] ' + (m.params.exceptionDetails.exception && m.params.exceptionDetails.exception.description || m.params.exceptionDetails.text || '').slice(0, 160)); });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text).slice(0, 140); return r.result && r.result.result ? r.result.result.value : '??'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.enable').catch(() => {});
  await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE }).catch(() => {});

  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
  let ready = false;
  for (let i = 0; i < 50; i++) { await sleep(1500); const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib,dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(),game:typeof window.game})`); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.lib === 'object' && o.dev === true) { ready = true; break; } }
  console.log('[wstest] engine ready:', ready);
  if (!ready) process.exit(2);

  console.log('[wstest] wss_mode cfg:', await evl(`(function(){try{return JSON.stringify({wss:get.config('wss_mode','connect'),cfg:get.config('wss_mode')})}catch(e){return 'ERR '+e.message}})()`));
  console.log('[wstest] connect:', await evl(`(function(){try{game.connect('127.0.0.1');return 'ok';}catch(e){return 'ERR '+e.message}})()`));

  const t0 = Date.now();
  while (Date.now() - t0 < 5000) {
    await sleep(300);
    const s = await evl(`(function(){try{if(!game.ws)return JSON.stringify({st:'NO-WS'});return JSON.stringify({st:game.ws.readyState,url:String(game.ws.url),online:!!game.online,cm:!!(typeof _status!=='undefined'&&_status.connectMode),wsid:game.wsid||null})}catch(e){return 'ERR '+e.message}})()`);
    console.log('[' + ((Date.now() - t0) / 1000).toFixed(1) + 's]', s);
    const o = {}; try { const p = JSON.parse(s); Object.assign(o, p); } catch (e) {}
    if (o.online && o.cm) { console.log('[wstest] CONNECTED'); break; }
  }
  console.log('--- console tail ---');
  console.log(logs.slice(-12).join('\n') || '(none)');
  ws.close();
})();