import fs from 'node:fs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const LOG = 'p96_online_full.log';
const out = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(l); };

async function mkClient(port) {
  const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const page = list.find(t => t.type === 'page' && (t.url === '' || t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const cons = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') cons.push(m.params.args.map(a => a.value ?? a.description ?? '').join(' ').slice(0, 160)); });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2500);
  const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { for (let k = 0; k < 5; k++) { try { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 130); return r.result && r.result.result ? r.result.result.value : 'EMPTY'; } catch (err) { await sleep(600); } } return 'FAIL'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html?nobot=1' }).catch(() => {});
  for (let i = 0; i < 40; i++) { await sleep(1500); const s = await evl('JSON.stringify({d:(function(){try{return window.__nn_lib?__nn_lib.config.dev:\'?\'}catch(e){return \'ERR\'}})()})'); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.d === true) break; }
  await evl(`(function(){ try { localStorage.setItem('noname_0.9_key', localStorage.getItem('noname_0.9_key') || ('k' + Date.now() + Math.floor(Math.random() * 1e5))); game.onlineKey = localStorage.getItem('noname_0.9_key'); lib.configOL = lib.configOL || {}; lib.configOL.mode = 'doudizhu'; lib.configOL.number = 3; } catch(e){} return 'prep'; })()`);
  return { port, ws, evl, cons };
}

(async () => {
  const A = await mkClient(9241);
  const B = await mkClient(9242);
  const C = await mkClient(9243);
  out('clients ready');
  for (const [c, nm] of [[A, 'HOST'], [B, 'JOIN'], [C, 'AI']]) {
    out(nm + ' connect: ' + await c.evl(`(function(){try{game.connect('127.0.0.1');return 'ok';}catch(e){return 'ERR '+e.message}})()`));
  }
  await sleep(3500);
  for (const [c, nm] of [[A, 'HOST'], [B, 'JOIN'], [C, 'AI']]) {
    out(nm + ' state: ' + await c.evl(`(function(){try{return JSON.stringify({online:!!game.online,cm:!!(typeof _status!=='undefined'&&_status.connectMode)})}catch(e){return 'ERR'}})()`));
  }
  out('HOST create: ' + await A.evl(`(function(){try{game.send('server','create', game.onlineKey, get.connectNickname(), lib.config.connect_avatar);return 'sent:'+game.onlineKey;}catch(e){return 'ERR '+e.message}})()`));
  await sleep(2500);
  out('HOST room: ' + await A.evl(`(function(){try{return JSON.stringify({roomId:game.roomId||null,onlineroom:!!game.onlineroom})}catch(e){return 'ERR'}})()`));
  // 起根 waitForPlayer + 周期泵（PRE_HEAD 桩已注入）
  out('HOST root: ' + await A.evl(`(function(){try{_status.event={finished:true,next:[],after:[]};_status.paused=false;_status.paused2=false;_status.over=false;game.waitForPlayer();window.__pump&&clearInterval(window.__pump);window.__pump=setInterval(function(){try{if(typeof game!=='undefined'&&game.loop)game.loop();}catch(e){}},50);return 'rooted';}catch(e){return 'EXC '+e.message}})()`));
  await sleep(2000);
  out('HOST room state: ' + await A.evl(`(function(){try{return JSON.stringify({ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?',cp:game.connectPlayers?('n='+game.connectPlayers.length):'no',waiting:!!(typeof _status!=='undefined'&&_status.waitingForPlayer),zhu:JSON.stringify(game.onlinezhu)})}catch(e){return 'ERR'}})()`));
  // JOIN/AI enter
  const rid = await A.evl('String(game.roomId||"")');
  for (const [c, nm] of [[B, 'JOIN'], [C, 'AI']]) {
    out(nm + ' enter: ' + await c.evl(`(function(){try{game.send('server','enter', ${JSON.stringify(rid)}, get.connectNickname(), lib.config.connect_avatar);return 'sent';}catch(e){return 'ERR '+e.message}})()`));
  }
  // 等房主 connectPlayers 座位有人加入（JOIN/AI）
  let seats = 0, seated = 0;
  for (let i = 0; i < 40 && seated < 2; i++) {
    await sleep(1500);
    const s = await A.evl(`(function(){try{var n=0;if(game.connectPlayers){for(var i=0;i<game.connectPlayers.length;i++){if(game.connectPlayers[i]&&game.connectPlayers[i].playerid)n++;}}return JSON.stringify({cp:game.connectPlayers?('n='+game.connectPlayers.length):'no',seated:n,waiting:!!(typeof _status!=='undefined'&&_status.waitingForPlayer)})}catch(e){return 'ERR'}})()`);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (i % 5 === 0) out('HOST seats-check ' + s);
    if (o.seated) seated = o.seated;
  }
  out('HOST seated=' + seated + ' (需≥2 即 3 座位：HOST+JOIN+AI)');
  // 房主开局：resume → waitForPlayer step1 → 对局创建
  out('HOST resume: ' + await A.evl(`(function(){try{game.resume();return 'resumed';}catch(e){return 'EXC '+e.message}})()`));
  // 等对局（players>0 或事件推进）
  for (let i = 0; i < 30; i++) {
    await sleep(1500);
    const sa = await A.evl(`(function(){try{return JSON.stringify({ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?',players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null,onlineroom:!!game.onlineroom})}catch(e){return 'ERR'}})()`);
    const sb = await B.evl(`(function(){try{return JSON.stringify({players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null})}catch(e){return 'ERR'}})()`);
    if (i % 5 === 0) out('[' + (i * 1.5) + 's] HOST=' + sa + ' JOIN=' + sb);
    let oa = {}; try { oa = JSON.parse(sa); } catch (e) {}
    if ((oa.players || 0) > 0) { out('GAME STARTED HOST=' + sa); break; }
  }
  out('[p96-full-result] see log; final states:');
  out('HOST: ' + await A.evl(`(function(){try{return JSON.stringify({players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null})}catch(e){return 'ERR'}})()`));
  out('JOIN: ' + await B.evl(`(function(){try{return JSON.stringify({players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null})}catch(e){return 'ERR'}})()`));
  out('AI  : ' + await C.evl(`(function(){try{return JSON.stringify({players:window.game&&game.players?game.players.length:-1,me:window.game&&game.me?(game.me.name1||game.me.name):null})}catch(e){return 'ERR'}})()`));
  for (const c of [A, B, C]) { try { c.ws.close(); } catch (e) {} }
})();
