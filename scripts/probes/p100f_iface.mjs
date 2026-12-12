// P99 件3 Q1 接口换实现：choose* 事件创建时 hook 写入固定选择 + auto=true 引擎原生提交
// 验三件：actionHistory.useCard 新增 / 手牌减少 / 跑完整局
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100f_iface.${RUN}.step.log`;
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };
async function evlPage(expression) {
  const list = await (await fetch('http://127.0.0.1:9222/json')).json();
  const page = list.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await sleep(600);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await send('Runtime.evaluate', { expression, returnByValue: true });
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 200);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
// 读 me 的 actionHistory useCard 桶计数 / hand / round / over
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:st?!!st.over:false,ev:st&&st.event?st.event.name:'?'})}catch(e){return 'ERR '+e.message}})()`;

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100f_iface.log', autoAssertHidden: false });
const results = [];
try {
  const N = parseInt(process.argv[2] || '3', 10);
  for (let gi = 0; gi < N; gi++) {
    const obs = await gym.reset();
    rec(`[game#${gi}] me=${obs.name}`);
    for (let i = 0; i < 30; i++) {
      const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
      let o = {}; try { o = JSON.parse(nm); } catch(e){}
      const evn = await evlPage(`(function(){try{var st=typeof _status!=='undefined'?_status:null;return st&&st.event?st.event.name:'?'}})()`);
      if ((o.hand || 0) > 0 && o.me) { rec(`[game#${gi}] in-game ${nm}`); break; }
      if (evn.indexOf('choose') === 0) { await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=_status.event;if(ev&&ev.switchToAuto)ev.switchToAuto();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`); }
      await sleep(1300);
    }
    await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
    // 安装 choose 事件创建时 hook：me 座位固定打第一张合法可出牌（引擎提交路径）
    const hookR = await evlPage(`(function(){try{
      if(window.__nnIfaceHook) return 'already';
      var proto = lib.element.player;
      window.__nnIface = { chooseToUseCalls: 0, injected: 0 };
      var makeWrap = function(orig, owner){
        return function(){
          var args = Array.prototype.slice.call(arguments);
          var player = this;
          var ev = orig.apply(this, args);
          window.__nnIface.chooseToUseCalls++;
          if (player === game.me && ev && ev.filterCard) {
            try {
              var hs = player.getCards('h');
              var pick = null;
              for (var i = 0; i < hs.length; i++) { try { if (ev.filterCard(hs[i], player)) { pick = hs[i]; break; } } catch(e){} }
              if (pick) {
                ev.ai1 = (function(w){ return function(c){ return c === w ? 100 : -1; }; })(pick);
                ev.ai2 = function(){ return 1; };
                ev.result = 'ai';
                _status.auto = true;
                window.__nnIface.injected++;
              }
            } catch(e){}
          }
          return ev;
        };
      };
      proto.chooseToUse = makeWrap(proto.chooseToUse, proto);
      // 实例补包（玩家方法为原型拷贝，须逐个替换；bot.js hookPlayers 同款）
      var g = game;
      for (var pi = 0; pi < g.players.length; pi++) {
        var p = g.players[pi];
        if (p && typeof p.chooseToUse === 'function' && !p._nnIfaceWrapped) {
          p.chooseToUse = makeWrap(p.chooseToUse, p);
          p._nnIfaceWrapped = true;
        }
      }
      return JSON.stringify({ hooked: true, protoType: typeof proto.chooseToUse, playerWrapped: g.players.length });
    }catch(e){return 'EXC ' + e.message}})()`);
    rec(`[game#${gi}] hook: ${hookR}`);
    // auto=true 让引擎原生提交，轮询三件+终局（先恢复 reset 遗留的初始挂起事件）
    await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=typeof _status!=='undefined'&&_status.event?_status.event:null;if(ev&&typeof ev.switchToAuto==='function'){try{ev.switchToAuto();}catch(e){}}if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`);
    let doneF = false, uc0 = -1, h0 = -1;
    const snap0 = await evlPage(SNAP_FN);
    try { const o = JSON.parse(snap0); uc0 = o.uc; h0 = o.hand; } catch(e){}
    rec(`[game#${gi}] snap0=${snap0}`);
    for (let k = 0; k < 60; k++) {
      await sleep(1000);
      const s = await evlPage(SNAP_FN);
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (k % 10 === 0) rec(`[game#${gi} t=${k}s] ${s} ifaceInj=${await evlPage(`(function(){try{return JSON.stringify(window.__nnIface)}catch(e){return '{}'}})()`)}`);
      if (o.over) { doneF = true; rec(`[game#${gi}] OVER at ${k}s ${s}`); break; }
    }
    const snapEnd = await evlPage(SNAP_FN);
    const ifaceEnd = await evlPage(`(function(){try{return JSON.stringify(window.__nnIface)}catch(e){return '{}'}})()`);
    let eo = {}; try { eo = JSON.parse(snapEnd); } catch(e){}
    const ucUp = (eo.uc || 0) > uc0;
    const handDown = eo.hand != null && h0 != null && eo.hand < h0;
    results.push({ gi, uc0, ucEnd: eo.uc, h0, hEnd: eo.hand, useCardNew: ucUp, handDown, fullGame: doneF, iface: ifaceEnd });
    rec(`[game#${gi}] END ${snapEnd} iface=${ifaceEnd} → useCard新增=${ucUp} hand减=${handDown} 完整局=${doneF}`);
  }
  rec('=== 三件判定 ===');
  results.forEach(r => rec(JSON.stringify(r)));
  const okAll = results.length >= 1 && results.every(r => r.useCardNew && r.handDown && r.fullGame);
  rec(`[conclusion] ${okAll ? '三项成立 → 接口可用，接学习策略进 Q2 信号测量' : '任一不成立 → 上报「真引擎 headless 注入路线动作提交不可达」带范围，用户拍板换载体'}`);
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }