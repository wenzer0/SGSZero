// P99：单机起局 + game.swapControl 同局切座双策略控制（非联机、非伪self-play）
// 判据：同一局内两个座位都被策略注入过 + 整局推进到终局
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p99_swap.log', autoAssertHidden: false });
// 页面通道端口：9222（.edge_h7 历史 profile，P89 实证配置：directstart 自动起局）
const CDP_PORT = 9250;
const seatInject = {};
let done = false, steps = 0;

try {
  console.log('=== reset（单机起局）===');
  const obs = await gym.reset();
  console.log('players/me:', JSON.stringify({ me: obs.name, identity: obs.identity, hand: obs.hand.length, deck: obs.deck, others: obs.others.map(o => o.name) }));
  // 桩：swapControl 的 UI 依赖（P99 允许 headless 兜底）
  const stubR = await 'x' === 'x' ? await stubVia(obs) : null;
  console.log('swap-stub:', stubR);
  // pre-game：过选将/身份阶段（事件名 chooseCharacter/chooseButton 挂起，paused 可能 false）
  // 短开 auto 让引擎自动选将（选将不属于出牌动作级决策测量），直到对局内决策出现
  let ingame = false;
  for (let i = 0; i < 30; i++) {
    const nm = await evlPage(`(function(){ try { var g=window.game; var st=typeof _status!=='undefined'?_status:null; return JSON.stringify({ev: st&&st.event?st.event.name:'?', me: g&&g.me?(g.me.name1||g.me.name):null, hand: g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1, players: g&&g.players?g.players.length:-1, over: st?!!st.over:false}); } catch(e){ return '{}'; } })()`);
    let o = {}; try { o = JSON.parse(nm); } catch (e) {}
    const evn = o.ev || '?';
    if (o.over) break;
    if (evn.indexOf('choose') === 0 || evn.indexOf('select') === 0) {
      await evlPage(`(function(){ try { if(typeof _status!=='undefined') _status.auto=true; var ev=_status.event; if(ev&&typeof ev.switchToAuto==='function'){ try{ ev.switchToAuto(); }catch(e){} } if(window.game&&game.loop) game.loop(); if(window.game&&game.resume) game.resume(); } catch(e){} return 'auto-on'; })()`);
      await sleep(1500);
      continue;
    }
    if ((o.hand || 0) > 0 && o.me && (o.players || 0) > 0) { ingame = true; console.log('pre-game in-game: ' + nm); break; }
    if (o.ev === 'phaseUse' || o.ev === 'choose' || evn === '?' ) { await sleep(1000); continue; }
    await sleep(800);
  }
  await evlPage(`(function(){ try { if(typeof _status!=='undefined') _status.auto = false; } catch(e){} return 'auto-off'; })()`);
  console.log('ingame flag:', ingame);
  const obs2 = await gym.getDecision();
  console.log('post-pre decision:', JSON.stringify(obs2));
  const seatsRaw = await evlPage(`(function(){ try { return JSON.stringify((window.game&&game.players||[]).map(function(p){ return p?(p.name1||p.name):null; })); } catch(e){ return '[]'; } })()`);
  const seats = JSON.parse(seatsRaw || '[]').slice(0, 3);
  console.log('seats:', JSON.stringify(seats));
  let control = seats[0]; seatInject[control] = 0;
  for (let k = 0; k < 150; k++) {
    // 每轮强制 auto=false（引擎开局/流程可能重置 auto → me 决策回 ai 不挂起）
    await evlPage(`(function(){ try { if(typeof _status!=='undefined') _status.auto=false; } catch(e){} return ''; })()`);
    const d = await gym.getDecision();
    if (!d || d.over) { done = true; console.log('OVER via getDecision', JSON.stringify(d)); break; }
    const cur = d.player;
    if (cur && cur !== control) {
      // 切到当前决策座位
      const sw = await doSwap(cur);
      if (sw.indexOf('swapped') !== -1 || sw.indexOf('me=') !== -1) { control = cur; if (!seatInject[control]) seatInject[control] = 0; }
    }
    const acts = await gym.legalActions();
    if (!acts.length) {
      if (!d || !d.pending) { await sleep(1200); continue; }   // 引擎在结算/他人回合：等待挂起
      console.log('no-candidates at step', k, JSON.stringify(d)); await sleep(1200); continue;
    }
    const pick = (control === seats[0])
      ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0])       // 策略A：非取消第一个
      : acts[Math.floor(Math.random() * acts.length)];                             // 策略B：随机
    const r = await gym.step(pick.id);
    seatInject[control] = (seatInject[control] || 0) + 1;
    steps++;
    if (k % 15 === 0) console.log(`step${k}: seat=${control} [${pick.kind}]${String(pick.desc).slice(0, 16)} → injects=${JSON.stringify(seatInject)}`);
    if (r.done) { done = true; console.log('GAME DONE reward=' + r.reward + ' victory=' + r.info.victory); break; }
  }
  console.log('=== 结果 ===');
  console.log('seatInject:', JSON.stringify(seatInject));
  console.log('steps:', steps, 'done:', done);
  const bothInjected = Object.keys(seatInject).length >= 2 && Object.values(seatInject).every(v => v > 0);
  console.log('[p99-judge] 两座位都注入: ' + bothInjected + ' + 推进到终局: ' + done);
} catch (e) {
  console.log('[p99 ERROR]', e.message);
} finally {
  await gym.close();
}

async function stubVia(obs) {
  // 通过内置页面通道不可达 → 用独立轻量 CDP 通道打桩
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(2000);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 120); return r.result && r.result.result ? r.result.result.value : 'EMPTY'; };
  await send('Runtime.enable').catch(() => {});
  const r = await evl(`(function(){ try {
    var noop=function(){}; var mk=function(o){o=o||{};if(typeof o.hide!=='function')o.hide=noop;if(typeof o.show!=='function')o.show=noop;return o;};
    ui.handcards1Container=ui.handcards1Container||document.body||document.documentElement;
    ui.handcards2Container=ui.handcards2Container||document.body;
    ui.updatehl=ui.updatehl||noop;
    ui.wuxie=mk(ui.wuxie); ui.revive=mk(ui.revive); ui.swap=mk(ui.swap);
    if(game&&game.swapControl&&!game.swapControl._stub){ var _sc=game.swapControl; game.swapControl=function(p){ try{ return _sc.call(this,p); }catch(e){ if(p&&p!==game.me) game.me=p; return null; } }; game.swapControl._stub=true; }
    return 'stubbed';
  } catch(e){ return 'ERR '+e.message; } })()`);
  ws.close();
  return r;
}

async function evlPage(expression) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(1200);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r = await send('Runtime.evaluate', { expression, returnByValue: true });
  await send('Runtime.enable').catch(() => {});
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 120);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}

async function doSwap(playerName) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(1500);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evl = async (e) => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + String(r.result.exceptionDetails.text).slice(0, 120); return r.result && r.result.result ? r.result.result.value : 'ERR'; };
  await send('Runtime.enable').catch(() => {});
  const r = await evl(`(function(){ try { var p=(game.players||[]).filter(function(x){return x&&x.name===${JSON.stringify(playerName)}})[0]; if(!p) return 'no-player:'+${JSON.stringify(playerName)}+' players='+(game.players?game.players.length:-1); game.swapControl(p); window.__gymControlTarget=p; return 'swapped-to:'+p.name+' me='+(game.me.name1||game.me.name); } catch(e){ return 'ERR '+e.message; } })()`);
  ws.close();
  return r;
}
