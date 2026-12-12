// P99 件2：useSeat（isMine 判定层补丁）同局双座位注入 —— 硬判据补测
// 与 swapControl（改状态）不同：useSeat patch lib.element.event.isMine → 目标座位
// 之后创建的事件按 isMine判定挂起 → 真实可控。两座位交替 useSeat → 双策略注入。
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p99b_useseat.log', autoAssertHidden: false });
const seatInject = {};
let done = false, steps = 0;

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
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 120);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}

try {
  const obs = await gym.reset();
  console.log('reset me:', obs.name, 'others:', JSON.stringify(obs.others.map(o => o && o.name)));
  // pre-game：等发牌（选将自动）
  for (let i = 0; i < 30; i++) {
    const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1,players:g&&g.players?g.players.map(function(p){return p?(p.name1||p.name):null}):[]})}catch(e){return '{}'}})()`);
    let o = {}; try { o = JSON.parse(nm); } catch(e){}
    const evn = await evlPage(`(function(){try{return (typeof _status!=='undefined'&&_status.event)?_status.event.name:'?'}})()`);
    if ((o.hand || 0) > 0 && o.me) { console.log('in-game:', nm); break; }
    if (evn.indexOf('choose') === 0) { await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=_status.event;if(ev&&ev.switchToAuto)ev.switchToAuto();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`); }
    await sleep(1500);
  }
  await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
  // 对局早期：useSeat 接管第二座位（isMine 补丁）
  const seats = JSON.parse(await evlPage(`(function(){try{return JSON.stringify((window.game&&game.players||[]).map(function(p){return p?(p.name1||p.name):null}))}catch(e){return '[]'}})()`));
  console.log('seats:', JSON.stringify(seats));
  const first = seats[0], second = seats[1] || seats[0];
  seatInject[first] = 0; seatInject[second] = 0;
  // 阶段切换制：先 me（first）段推进开局（处理 me 先手旧判定挂起）→ useSeat(second)
  // → second 段（新事件按新 isMine 挂起）→ useSeat(first) → 交替；双策略各控一座位
  let control = first; let since = 0; const phaseLen = 12;
  console.log('start ctl=me(' + first + ')');
  for (let k = 0; k < 400; k++) {
    await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
    const d = await gym.getDecision();
    if (d && d.over) { done = true; console.log('OVER:', JSON.stringify(d)); break; }
    const acts = await gym.legalActions();
    if (!acts.length) { if (!d || !d.pending) { await sleep(900); continue; } await sleep(700); continue; }
    const pick = (control === second)
      ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0])
      : acts[Math.floor(Math.random() * acts.length)];
    const r = await gym.step(pick.id);
    seatInject[control] = (seatInject[control] || 0) + 1;
    steps++; since++;
    if (k % 25 === 0) console.log(`k=${k} ctl=${control} [${pick.kind}] → injects=${JSON.stringify(seatInject)}`);
    if (r.done) { done = true; console.log('GAME DONE reward=' + r.reward + ' victory=' + r.info.victory); break; }
    // 段切换：注入 phaseLen 步后 useSeat 切另一座位（新事件按新判定挂起）
    if (since >= phaseLen) { control = (control === second) ? first : second; seatInject[control] = seatInject[control] || 0; console.log('switch useSeat → ' + control + ': ' + await gym.useSeat(control)); since = 0; }
  }
  console.log('=== 结果 ===');
  console.log('seatInject:', JSON.stringify(seatInject));
  console.log('steps:', steps, 'done:', done);
  const keys = Object.keys(seatInject).filter(n => n && n !== 'undefined');
  const judge = keys.length >= 2 && keys.every(n => (seatInject[n] || 0) >= 1) && done === true;
  console.log('[p99b-judge] 两座位各≥1注入(keys=' + JSON.stringify(keys) + ') + 终局(done=' + done + ') → ' + (judge ? '达成' : '未达成'));
} catch (e) {
  console.log('[p99b ERROR]', e.message);
} finally {
  await gym.close();
}
