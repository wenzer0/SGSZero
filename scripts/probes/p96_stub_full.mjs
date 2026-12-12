import fs from 'node:fs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const OUT = 'p96_stub_full.log';
const out = l => { fs.appendFileSync(OUT, l + '\n'); console.log(l); };
(async () => {
  const list = await (await fetch('http://127.0.0.1:9241/json')).json();
  const page = list.find(t => t.type === 'page' && (t.url === '' || t.url.indexOf('127.0.0.1:8089') !== -1));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const cons = []; const excs = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
    if (m.method === 'Runtime.consoleAPICalled') cons.push('[' + m.params.type + '] ' + m.params.args.map(a => a.value ?? a.description ?? '').join(' ').slice(0, 240));
    if (m.method === 'Runtime.exceptionThrown') { const d = m.params.exceptionDetails; excs.push('@' + (d.url || '') + ':' + (d.lineNumber || 0) + ' ' + (d.exception && d.exception.description || '').split('\n')[0].slice(0, 160)); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2500);
  const send = (method, params = {}, ms = 15000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('TMO ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { for (let k = 0; k < 5; k++) { try { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 140); return r.result && r.result.result ? r.result.result.value : 'EMPTY'; } catch (err) { await sleep(600); } } return 'FAIL'; };
  await send('Runtime.enable').catch(() => {});
  await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html?nobot=1' }).catch(() => {});
  for (let i = 0; i < 40; i++) { await sleep(1500); const s = await evl('JSON.stringify({d:(function(){try{return window.__nn_lib?__nn_lib.config.dev:\'?\'}catch(e){return \'ERR\'}})()})'); let o = {}; try { o = JSON.parse(s); } catch (e) {} if (o.d === true) break; }
  const stub = await evl(`(function(){ try {
    lib.config.debug = true;
    var noop = function(){}; var cl = { add:noop, remove:noop, toggle:noop, contains:function(){return false;}, addClass:noop, removeClass:noop };
    var mk = function(o){ o = o || {}; ['hide','show'].forEach(function(m){ if(typeof o[m]!=='function') o[m]=noop; }); o.classList = o.classList || cl; o.style = o.style || {}; return o; };
    ui.auto = mk(ui.auto); ui.pause = mk(ui.pause); ui.arena = mk(ui.arena);
    if (ui.arena && typeof ui.arena.appendChild !== 'function') ui.arena.appendChild = noop;
    if (ui.arena && typeof ui.arena.removeChild !== 'function') ui.arena.removeChild = noop;
    if (ui.arena) ui.arena.innerHTML = ui.arena.innerHTML || '';
    ['system','roomInfo','chat','connecting','player'].forEach(function(k){
      if (ui.create && ui.create[k] && !ui.create[k]._stub) { var orig = ui.create[k]; ui.create[k] = function(){ try { return orig.apply(this, arguments); } catch(e){ return null; } }; ui.create[k]._stub = true; }
    });
    return 'stubbed';
  } catch(e){ return 'ERR ' + e.message; } })()`);
  out('stub: ' + stub);
  await evl(`(function(){ try { localStorage.setItem('noname_0.9_key', localStorage.getItem('noname_0.9_key') || ('k' + Date.now() + Math.floor(Math.random() * 1e5))); game.onlineKey = localStorage.getItem('noname_0.9_key'); lib.configOL = lib.configOL || {}; lib.configOL.mode = 'doudizhu'; lib.configOL.number = 3; } catch(e){} return 'prep'; })()`);
  await evl(`(function(){try{game.connect('127.0.0.1');return 'ok';}catch(e){return 'ERR '+e.message}})()`);
  await sleep(3000);
  await evl(`(function(){try{game.send('server','create', game.onlineKey, get.connectNickname(), lib.config.connect_avatar);return 'sent';}catch(e){return 'ERR '+e.message}})()`);
  await sleep(2500);
  out('room: ' + await evl(`(function(){try{return JSON.stringify({roomId:game.roomId||null,onlineroom:!!game.onlineroom})}catch(e){return 'ERR'}})()`));
  out('pump: ' + await evl(`(function(){try{_status.event={finished:true,next:[],after:[]};_status.paused=false;_status.paused2=false;_status.over=false;game.waitForPlayer();window.__pump&&clearInterval(window.__pump);window.__pump=setInterval(function(){try{if(typeof game!=='undefined'&&game.loop)game.loop();}catch(e){}},50);return 'pumped';}catch(e){return 'EXC '+e.message}})()`));
  const probe = () => evl(`(function(){try{return JSON.stringify({ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?',cp:game.connectPlayers?('n='+game.connectPlayers.length):'no',waiting:!!(typeof _status!=='undefined'&&_status.waitingForPlayer),zhu:JSON.stringify(game.onlinezhu)})}catch(e){return 'ERR'}})()`);
  for (let i = 0; i < 10; i++) { await sleep(1200); out('[' + (i * 1.2).toFixed(1) + 's] ' + (await probe())); }
  out('=== exceptions (' + excs.length + ') ==='); excs.slice(-10).forEach(l => out(l));
  out('=== console tail (' + cons.length + ') ==='); cons.slice(-12).forEach(l => out(l));
  ws.close();
})();
