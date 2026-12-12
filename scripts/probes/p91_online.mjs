// p91_online.mjs —— P91 件0：真引擎联机 self-play 双实例握手与房间建立
// 架构：server.js(8080) + 3 个 CDP 客户端（headless edge，独立 profile）
//   A(host): game.connect → 创建房间(doudizhu) → 房主等满员 → 开始
//   B(join): 加入 A 的房间（注入验证座位 1）
//   C(ai)  : 加入 A 的房间 + auto=true（第三人由引擎内置 AI 打）
// 用法: node p91_online.mjs <hostPort> <joinPort> <aiPort> [roomId]
const HOST = process.argv[2] || '9241';
const JOIN = process.argv[3] || '9242';
const AI = process.argv[4] || '9243';
const PRE_ROOM = process.argv[5] || null;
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

async function makeClient(port) {
  const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  let page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
  if (!page) { const r = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' }); page = await r.json(); }
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map(); const logs = [];
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') { const line = (m.params.args || []).map(a => a.value ?? a.description ?? '').join(' ').slice(0, 120); logs.push(line); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  // 连接热身：首次 CDP 调用若在页面事件循环热身窗口内发出会超时挂起，先等 2.5s
  await sleep(2500);
  const send = (method, params = {}, ms = 20000) => new Promise((res, rej) => { const i = ++id; const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('CDP-TIMEOUT ' + method)); } }, ms); pending.set(i, m => { clearTimeout(t); res(m); }); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => {
    let lastErr = null;
    for (let k = 0; k < 4; k++) {
      try {
        const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }, 15000);
        if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0, 180);
        return r.result && r.result.result ? r.result.result.value : 'NULL';
      } catch (err) { lastErr = err; await sleep(1500 + k * 500); }
    }
    throw lastErr;
  };
  await send('Runtime.enable').catch(() => {});
  await send('Page.enable').catch(() => {});
  await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE }).catch(() => {});
  return { port, ws, send, evl, logs };
}

async function navAndReady(c, label) {
  // 始终导航：确保新文档在 PRE（banned 等）注入之后加载，否则扩展活跃会卡死 connect 流程
  let navErr = null;
  for (let attempt = 0; attempt < 2; attempt++) {
    try { await c.send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html?nobot=1', }, 30000); navErr = null; break; }
    catch (e) { navErr = e.message; await sleep(1500); }
  }
  if (navErr) console.log(`[${label}] nav warn: ${navErr}`);
  let ok = false;
  for (let i = 0; i < 60; i++) {
    await sleep(1500);
    const s = await c.evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game})`);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (o.lib === 'object' && o.dev === true) { ok = true; break; }
  }
  console.log(`[${label}] ${ok ? 'engine ready' : 'FAIL'}`);
  return ok;
}

async function gotoConnect(c, label) {
  // 设联机需要的 config（nickname/avatar）后连接服务器
  await c.evl(`(() => { try { localStorage.setItem('noname_0.9_key', localStorage.getItem('noname_0.9_key') || ('k' + Date.now() + Math.floor(Math.random() * 1e5))); if (window.game) { game.onlineKey = localStorage.getItem('noname_0.9_key'); } if (window.game && game.saveConfig) { game.saveConfig('connect_avatar', lib.config.connect_avatar || 0, 'connect'); } } catch(e){} return 'ok'; })()`);
  // hook game.connect 观测 ws 生命周期
  await c.evl(`(function(){ if (window.__wshooked) return 'already'; window.__wshooked = true; window.__wso = null; try { var _c = window.game.connect; window.game.connect = function(ip, cb){ var r = _c.call(this, ip, cb); setTimeout(function(){ try { var w = window.game.ws; if (!w) return; window.__wso = { url: String(w.url), st: w.readyState }; w.addEventListener('open', function(){ window.__wso.st = w.readyState; window.__wso.openT = Date.now(); }); w.addEventListener('message', function(e){ window.__wso.lastMsg = String(e.data).slice(0, 120); }); w.addEventListener('error', function(e){ window.__wso.err = true; }); w.addEventListener('close', function(e){ window.__wso.closedT = Date.now(); window.__wso.closeCode = e.code; }); } catch (err) { window.__wso = { hookErr: String(err) }; } }, 0); return r; }; } catch(e){ window.__wso = { hookFail: String(e) }; } return 'hooked'; })()`);
  const r = await c.evl(`(() => { try { game.connect('127.0.0.1'); return 'connect-called'; } catch(e){ return 'ERR ' + e.message; } })()`);
  console.log(`[${label}] ${r}`);
  let connected = false;
  for (let i = 0; i < 40; i++) {
    await sleep(1500);
    const s = await c.evl(`(() => { try { return JSON.stringify({online:!!game.online, connectMode:!!(typeof _status!=='undefined'&&_status.connectMode), wsid:game.wsid||null, key:typeof game.onlineKey, wso:window.__wso||null}); } catch(e){ return '{}'; } })()`);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (o.online && o.connectMode) { connected = true; console.log(`[${label}] connected ${s}`); break; }
    if (i % 5 === 0) console.log(`[${label}] wait ${s}`);
  }
  return connected;
}

async function main() {
  // 服务器已在外部起（8080）。
  // 客户端 A host
  const A = await makeClient(HOST);
  const B = await makeClient(JOIN);
  const C = await makeClient(AI);
  console.log('=== 客户端就绪 HOST=' + HOST + ' JOIN=' + JOIN + ' AI=' + AI + ' ===');
  const a1 = await navAndReady(A, 'HOST'); if (!a1) process.exit(2);
  const b1 = await navAndReady(B, 'JOIN'); if (!b1) process.exit(3);
  const c1 = await navAndReady(C, 'AI'); if (!c1) process.exit(4);

  const a2 = await gotoConnect(A, 'HOST');
  const b2 = await gotoConnect(B, 'JOIN');
  const c2 = await gotoConnect(C, 'AI');
  if (!a2 || !b2 || !c2) { console.log('[FAIL] not all connected'); process.exit(5); }

  // AI 客户端开 auto（第三人由内置 AI 打）
  await C.evl(`(() => { try { if (typeof _status !== 'undefined') _status.auto = true; } catch(e){} return ''; })()`);

  // HOST 创建房间（doudizhu）
  const createR = await A.evl(`(() => { try {
    game.onlineKey = game.onlineKey || localStorage.getItem('noname_0.9_key');
    const roomId = game.onlineKey;
    game.roomId = roomId;
    lib.configOL = lib.configOL || {}; lib.configOL.mode = 'doudizhu';
    game.send('server','create', roomId, get.connectNickname(), lib.config.connect_avatar);
    return 'create-sent:' + roomId;
  } catch(e){ return 'ERR ' + e.message; } })()`);
  console.log('[HOST]', createR);
  const roomId = PRE_ROOM || (typeof createR === 'string' ? createR.split(':').pop() : null);

  // 等 HOST 房间建好（waitingForPlayer 状态 / game.onlineroom）
  let hostRoom = null;
  for (let i = 0; i < 30; i++) {
    await sleep(1500);
    const s = await A.evl(`(() => { try { return JSON.stringify({roomId:game.roomId||null, onlineroom:!!game.onlineroom, waiting:!!(typeof _status!=='undefined'&&_status.waitingForPlayer), players:game.connectPlayers?(game.connectPlayers.length||game.connectPlayers.length):null}); } catch(e){ return '{}'; } })()`);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (o.roomId) { hostRoom = o; console.log('[HOST] room ' + JSON.stringify(o)); break; }
  }
  if (!hostRoom) { console.log('[FAIL] host room not created'); console.log('A logs tail:', A.logs.slice(-10)); process.exit(6); }

  // P92 修正：不裸 send('create') 绕过流程——触发布局本身的房间事件
  // game.waitForPlayer() → waitForPlayer 事件 step0 → createServer + connectPlayers(game.ip)
  //   + waitingForPlayer=true（唯一构建 connectPlayers 的路径 L15717）
  const wfp = await A.evl(`(() => { try { if (!game.ip) { game.ip = (typeof _status!=='undefined'&&_status.ip) ? get.trimip(_status.ip) : '127.0.0.1'; } lib.configOL = lib.configOL || {}; lib.configOL.mode = 'doudizhu'; if (!lib.configOL.number) lib.configOL.number = 3; game.waitForPlayer(); return 'waitForPlayer-called'; } catch(e){ return 'ERR ' + e.message; } })()`);
  console.log('[HOST] waitForPlayer:', wfp);

  // JOIN + AI 加入
  for (const [c, lbl] of [[B, 'JOIN'], [C, 'AI']]) {
    const rr = await c.evl(`(() => { try { game.send('server','enter', ${JSON.stringify(hostRoom.roomId)}, get.connectNickname(), lib.config.connect_avatar); return 'enter-sent'; } catch(e){ return 'ERR ' + e.message; } })()`);
    console.log(`[${lbl}]`, rr);
  }
  // 等房间 3 人（connectPlayers 构建 + waitingForPlayer 置位后，席位=加入玩家数）
  let seats = 0;
  for (let i = 0; i < 90; i++) {
    await sleep(1500);
    const s = await A.evl(`(() => { try { return JSON.stringify({connectPlayers:game.connectPlayers?('n='+game.connectPlayers.length):'no', waiting:!!(typeof _status!=='undefined'&&_status.waitingForPlayer), onlinezhu:JSON.stringify(game.onlinezhu), roomId:game.roomId||null}); } catch(e){ return '{}'; } })()`);
    let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
    if (i % 5 === 0) console.log(`[HOST] rcheck ${s}`);
    const cpv = o.connectPlayers || '';
    if (cpv.indexOf('n=') === 0) { seats = parseInt(cpv.replace('n=', ''), 10); }
    if (seats >= 3) { console.log('[HOST] room full, seats=' + seats + ' ' + s); break; }
  }
  console.log('[HOST] final seats=', seats, 'waiting=', '(见 rcheck)');
  if (seats < 3) { console.log('[FAIL] room not full (seats=' + seats + ')'); console.log('logs HOST:', A.logs.slice(-12)); process.exit(7); }
  console.log('[HOST] room full seats=' + seats);

  // HOST 开始对局（走 startButton 的等待逻辑）
  const startR = await A.evl(`(() => { try {
    // 房主开始：调用创建房间的「启」逻辑——startButton 存在则触发
    if (typeof ui !== 'undefined' && ui.createRoomButton) { ui.createRoomButton.click(); return 'clicked-createRoomButton'; }
    return 'no-createRoomButton; direct try start';
  } catch(e){ return 'ERR ' + e.message; } })()`);
  console.log('[HOST] start trigger:', startR);

  // 等待各方进入对局（game.me / players）
  console.log('=== 等待对局 ===');
  for (let i = 0; i < 60; i++) {
    await sleep(2000);
    const sa = await A.evl(`(() => { try { return JSON.stringify({me:game.me?(game.me.name1||game.me.name):null, players:game.players?game.players.length:-1, ev:(typeof _status!=='undefined'&&_status.event)?_status.event.name:'?', over:(typeof _status!=='undefined')?!!_status.over:false}); } catch(e){ return '{}'; } })()`);
    let oa = {}; try { oa = JSON.parse(sa); } catch (e) { oa = {}; }
    if ((oa.players || 0) > 0 && oa.me) { console.log('[HOST] inGame ' + sa); break; }
    if (i % 5 === 4) console.log('[HOST] wait-game ' + sa);
  }
  const sb = await B.evl(`(() => { try { return JSON.stringify({me:game.me?(game.me.name1||game.me.name):null, players:game.players?game.players.length:-1, online:!!game.online}); } catch(e){ return '{}'; } })()`);
  const sc = await C.evl(`(() => { try { return JSON.stringify({me:game.me?(game.me.name1||game.me.name):null, players:game.players?game.players.length:-1, online:!!game.online, auto:(typeof _status!=='undefined')?!!_status.auto:false}); } catch(e){ return '{}'; } })()`);
  console.log('[JOIN]', sb);
  console.log('[AI]', sc);
  console.log('[p91-online-result] hostRoom=' + hostRoom.roomId + ' seats=' + seats);
  console.log('HOST logs tail:', A.logs.slice(-8).join(' | '));
  for (const c of [A, B, C]) { try { c.ws.close(); } catch (e) {} }
  process.exit(0);
}
main().catch(e => { console.log('[p91-online ERROR]', e.message); process.exit(9); });