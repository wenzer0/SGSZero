import fs from 'node:fs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const LOG = 'p98_gs.log';
const out = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(l); };
const PATCH = process.argv.includes('--patch');

async function mkClient(port) {
  const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const page = list.find(t => t.type === 'page' && (t.url === '' || t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const excs = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
    if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; excs.push('@' + (d.url || '') + ':' + (d.lineNumber || 0) + ' ' + (d.exception && d.exception.description || '').split('\n')[0].slice(0, 150) + ' :: ' + ((d.stackTrace && d.stackTrace.callFrames) ? d.stackTrace.callFrames.map(f => f.functionName).slice(0, 4).join('<-') : '')); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2500);
  const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { for (let k = 0; k < 5; k++) { try { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 130); return r.result && r.result.result ? r.result.result.value : 'EMPTY'; } catch (err) { await sleep(600); } } return 'FAIL'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html?nobot=1' }).catch(() => {});
  for (let i = 0; i < 40; i++) { await sleep(1500); const s = await evl('JSON.stringify({d:(function(){try{return window.__nn_lib?__nn_lib.config.dev:\'?\'}catch(e){return \'ERR\'}})()})'); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.d === true) break; }
  await evl(`(function(){ try { localStorage.setItem('noname_0.9_key', localStorage.getItem('noname_0.9_key') || ('k' + Date.now() + Math.floor(Math.random() * 1e5))); game.onlineKey = localStorage.getItem('noname_0.9_key'); lib.configOL = lib.configOL || {}; lib.configOL.mode = 'doudizhu'; lib.configOL.number = 3; } catch(e){} return 'prep'; })()`);
  return { port, ws, evl, excs };
}

(async () => {
  const A = await mkClient(9241), B = await mkClient(9242), C = await mkClient(9243);
  for (const [c, nm] of [[A, 'HOST'], [B, 'JOIN'], [C, 'AI']]) await c.evl(`(function(){try{game.connect('127.0.0.1');return 'ok';}catch(e){return 'ERR'}})()`);
  await sleep(3500);
  await A.evl(`(function(){try{game.send('server','create', game.onlineKey, get.connectNickname(), lib.config.connect_avatar);return 'sent';}catch(e){return 'ERR'}})()`);
  await sleep(2500);
  // 起根 + 泵（HOST）
  await A.evl(`(function(){try{_status.event={finished:true,next:[],after:[]};_status.paused=false;_status.paused2=false;_status.over=false;game.waitForPlayer();window.__pump&&clearInterval(window.__pump);window.__pump=setInterval(function(){try{if(typeof game!=='undefined'&&game.loop)game.loop();}catch(e){}},50);return 'rooted';}catch(e){return 'EXC'}})()`);
  await sleep(2000);
  const rid = await A.evl('String(game.roomId||"")');
  for (const [c, nm] of [[B, 'JOIN'], [C, 'AI']]) await c.evl(`(function(){try{game.send('server','enter', ${JSON.stringify(rid)}, get.connectNickname(), lib.config.connect_avatar);return 'sent';}catch(e){return 'ERR'}})()`);
  // 等 seated>=2
  for (let i = 0; i < 30; i++) { await sleep(1500); const s = await A.evl(`(function(){try{var n=0;if(game.connectPlayers){for(var j=0;j<game.connectPlayers.length;j++){if(game.connectPlayers[j]&&game.connectPlayers[j].playerid)n++;}}return JSON.stringify({seated:n,waiting:!!(typeof _status!=='undefined'&&_status.waitingForPlayer)})}catch(e){return 'ERR'}})()`); let o = {}; try { o = JSON.parse(s); } catch(e){} if (o.seated >= 2) { out('HOST seated=' + o.seated); break; } }
  // 若 patch：给 gameStart 处理加判空桩（P98 ②修复；join/AI 侧 ensure 也加）
  if (PATCH) {
    const gsPatch = `(function(){ try {
      if (lib.message.client.gameStart && !lib.message.client.gameStart._patched) {
        var orig = lib.message.client.gameStart;
        lib.message.client.gameStart = function(){ if (!game.connectPlayers) game.connectPlayers = []; try { return orig.apply(this, arguments); } catch(e){ return null; } };
        lib.message.client.gameStart._patched = true;
      }
      return 'gs-patched';
    } catch(e){ return 'ERR ' + e.message; } })()`;
    out('patch HOST: ' + await A.evl(gsPatch));
    out('patch JOIN: ' + await B.evl(gsPatch));
    out('patch AI  : ' + await C.evl(gsPatch));
  }
  // HOST 开局 resume
  out('resume: ' + await A.evl(`(function(){try{game.resume();return 'resumed';}catch(e){return 'EXC '+e.message}})()`));
  // 观察同局
  for (let i = 0; i < 12; i++) {
    await sleep(1500);
    const sa = await A.evl(`(function(){try{return JSON.stringify({players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null,ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?'})}catch(e){return 'ERR'}})()`);
    const sb = await B.evl(`(function(){try{return JSON.stringify({players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null})}catch(e){return 'ERR'}})()`);
    if (i % 3 === 0) out('[' + (i * 1.5) + 's] H=' + sa + ' J=' + sb);
    let oa = {}; try { oa = JSON.parse(sa); } catch(e) {}
    if ((oa.players || 0) > 0 && oa.me) { out('IN-GAME H=' + sa + ' J=' + sb); break; }
  }
  out('--- exceptions ---');
  for (const [c, nm] of [[A, 'HOST'], [B, 'JOIN'], [C, 'AI']]) {
    if (c.excs.length) { out(nm + ' (' + c.excs.length + '):'); c.excs.slice(-5).forEach(e => out('  ' + e)); }
    else out(nm + ': none');
  }
  for (const c of [A, B, C]) { try { c.ws.close(); } catch(e){} }
})();
