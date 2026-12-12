// P99 件3 路径A：actionHistory.useCard 桶判出牌（bot.js 现成路径，绕开 hook 争议）
// 注入主动牌前后读 useCard 记录数与手牌；判据：新增记录 >0 且手牌减少 → 出牌提交成功
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100d_hist.${RUN}.step.log`;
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
// 读 me 的 actionHistory useCard 桶计数（bot.js L231-265 同款）
const CNT_FN = `(function(){try{var p=window.game&&game.me;if(!p||!Array.isArray(p.actionHistory))return -1;var n=0;for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}return n;}catch(e){return -2}})()`;
const HAND_FN = `(function(){try{var p=window.game&&game.me;return p&&p.getCards?p.getCards('h').length:-1}catch(e){return -1}})()`;

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100d_hist.log', autoAssertHidden: false });
try {
  const obs = await gym.reset();
  rec('me=' + obs.name);
  for (let i = 0; i < 30; i++) {
    const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
    let o = {}; try { o = JSON.parse(nm); } catch(e){}
    const evn = await evlPage(`(function(){try{var st=typeof _status!=='undefined'?_status:null;return st&&st.event?st.event.name:'?'}})()`);
    if ((o.hand || 0) > 0 && o.me) { rec('in-game ' + nm); break; }
    if (evn.indexOf('choose') === 0) { await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=_status.event;if(ev&&ev.switchToAuto)ev.switchToAuto();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`); }
    await sleep(1400);
  }
  await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
  const ACTIVE = ['shan', 'tao', 'jiu', 'wuxie'];
  let attempts = 0, useSeen = 0;
  for (let k = 0; k < 80 && attempts < 12; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) { await sleep(600); continue; }
    if (evn === 'chooseToUse') {
      const cardAct = acts.find(a => a.kind === 'card' && String(a.desc).indexOf('[取消]') !== 0 && !ACTIVE.some(p => String(a.desc).indexOf(p) === 0));
      if (cardAct) {
        const ucBefore = await evlPage(CNT_FN);
        const hBefore = await evlPage(HAND_FN);
        const r = await gym.step(cardAct.id);
        attempts++;
        const info = r.info || {};
        await sleep(2500);
        const ucAfter = await evlPage(CNT_FN);
        const hAfter = await evlPage(HAND_FN);
        const usedUp = (parseInt(ucAfter, 10) > parseInt(ucBefore, 10));
        const handDown = (parseInt(hAfter, 10) < parseInt(hBefore, 10));
        if (usedUp && handDown) useSeen++;
        rec(`[att${attempts}] pick=${cardAct.desc} uc:${ucBefore}->${ucAfter} hand:${hBefore}->${hAfter} 出牌=${usedUp && handDown ? '✓' : '✗'} injected=${info.injected||'-'} fb=${info.fallback||'-'} reason=${info.reason||'ok'}`);
        continue;
      }
    }
    const alt = acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0];
    await gym.step(alt.id);
  }
  rec(`[conclusion] 主动牌注入尝试=${attempts}，出牌成功样本=${useSeen} → ${useSeen > 0 ? '出牌提交成功（actionHistory useCard 新增+手牌减）' : '主动牌注入样本内未见 useCard 新增（详见各 att 行）'}`);
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }