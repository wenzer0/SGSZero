// P99 件3：目标类 use 断点定位——hook ai.basic.chooseCard/chooseTarget/ui.click.ok/game.useCard 计数
// 注入目标类牌后读计数：确定断点在 chooseCard→chooseTarget→ok→useCard 链的哪一步
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100c_touse_loc.${RUN}.step.log`;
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

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100c_touse_loc.log', autoAssertHidden: false });
try {
  const obs = await gym.reset();
  rec('me=' + obs.name);
  // pre-game：过选将
  for (let i = 0; i < 30; i++) {
    const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
    let o = {}; try { o = JSON.parse(nm); } catch(e){}
    const evn = await evlPage(`(function(){try{var st=typeof _status!=='undefined'?_status:null;return st&&st.event?st.event.name:'?'}})()`);
    if ((o.hand || 0) > 0 && o.me) { rec('in-game ' + nm); break; }
    if (evn.indexOf('choose') === 0) { await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=_status.event;if(ev&&ev.switchToAuto)ev.switchToAuto();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`); }
    await sleep(1400);
  }
  await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
  // hook 计数
  const hook = await evlPage(`(function(){try{
    window.__hc={cc:0,ct:0,ok:0,uc:0};
    if(window.ai&&ai.basic&&ai.basic.chooseCard&&!ai.basic.chooseCard._h){var g1=ai.basic.chooseCard;ai.basic.chooseCard=function(){window.__hc.cc++;return g1.apply(this,arguments);};ai.basic.chooseCard._h=1;}
    if(window.ai&&ai.basic&&ai.basic.chooseTarget&&!ai.basic.chooseTarget._h){var g2=ai.basic.chooseTarget;ai.basic.chooseTarget=function(){window.__hc.ct++;return g2.apply(this,arguments);};ai.basic.chooseTarget._h=1;}
    if(window.ui&&ui.click&&ui.click.ok&&!ui.click.ok._h){var g3=ui.click.ok;ui.click.ok=function(){window.__hc.ok++;return g3.apply(this,arguments);};ui.click.ok._h=1;}
    if(window.game&&game.useCard&&!game.useCard._h){var g4=game.useCard;game.useCard=function(){window.__hc.uc++;return g4.apply(this,arguments);};game.useCard._h=1;}
    return 'hooked';
  }catch(e){return 'ERR '+e.message}})()`);
  rec('hook: ' + hook);
  // 目标类探测：chooseToUse 注入卡片后读 hook 计数
  let attempts = 0, found = false;
  for (let k = 0; k < 40 && attempts < 8; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) { await sleep(700); continue; }
    if (evn === 'chooseToUse') {
      const cardAct = acts.find(a => a.kind === 'card' && String(a.desc).indexOf('[取消]') !== 0);
      if (cardAct) {
        const before = await evlPage(`(function(){try{var st=typeof _status!=='undefined'?_status:null;var ev=st&&st.event;return JSON.stringify({hand:game.me?game.me.getCards('h').length:-1,hasFT:!!(ev&&ev.filterTarget&&typeof ev.filterTarget==='function')})}catch(e){return '{}'}})()`);
        const r = await gym.step(cardAct.id);
        attempts++;
        const info = r.info || {};
        await sleep(3000);
        const after = await evlPage(`(function(){try{var ev=typeof _status!=='undefined'&&_status.event?_status.event:null;return JSON.stringify({evName:ev?ev.name:'?',step:ev?ev.step:'?',im:!!(typeof _status!=='undefined'&&_status.imchoosing),pa:!!(typeof _status!=='undefined'&&_status.paused),hand:game.me?game.me.getCards('h').length:-1,hc:window.__hc})}catch(e){return 'ERR '+e.message}})()`);
        rec(`[att${attempts}] ev=${evn} pick=${cardAct.desc} before=${before} injected=${info.injected||'-'} reason=${info.reason||'ok'} after3s=${after}`);
        let ao = {}; try { ao = JSON.parse(after); } catch(e){}
        if (ao.hc && ao.hc.uc > 0) { rec('>> game.useCard 被调 → use 链有执行'); found = true; break; }
        if (ao.hand != null && before.indexOf('"hand":') !== -1) { try { const bhand = parseInt(before.match(/"hand":(\d+)/)[1], 10); if (ao.hand < bhand) { rec('>> 手牌减少 → use 打出'); found = true; break; } } catch(e){} }
        // 其它 chooseToUse 决策：注入取消（避免多余出牌干扰下一目标类机会）
        continue;
      }
    }
    const alt = acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0];
    await gym.step(alt.id);
  }
  const hc = await evlPage(`(function(){try{return JSON.stringify(window.__hc||null)}catch(e){return 'ERR'}})()`);
  rec('final hc: ' + hc);
  rec(found ? '[定位] see >> lines above (use 链有执行路径)' : '[定位] 8 次尝试内未见 use 打出/useCard 调用（断点见各 att after3s 的 hc 计数）');
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }