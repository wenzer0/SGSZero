// P99 件3 路径A 有界采集：进攻牌白名单(sha/锦囊)跨局采 N≥5，判 useCard 桶新增&&手牌减
// 每 k 轮 rec 摘要（evn+候选数）落盘；两类落点判定
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100e_hist.${RUN}.step.log`;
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
// 进攻牌白名单（cardTag 前缀；装备/判定/响应牌显式排除）
const OFFENSE = ['sha', 'wuzhong', 'shunshou', 'guohe', 'jiedao', 'huogong', 'juedou', 'nanman', 'wanjian'];
const CNT_FN = `(function(){try{var p=window.game&&game.me;if(!p||!Array.isArray(p.actionHistory))return -1;var n=0;for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}return n;}catch(e){return -2}})()`;
const HAND_FN = `(function(){try{var p=window.game&&game.me;return p&&p.getCards?p.getCards('h').length:-1}catch(e){return -1}})()`;

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100e_hist.log', autoAssertHidden: false });
const inj = [];
try {
  let attempts = 0, useSeen = 0;
  for (let gi = 0; gi < 4 && attempts < 12; gi++) {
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
    // 局内采集
    for (let k = 0; k < 50; k++) {
      const d = await gym.getDecision();
      const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
      const acts = await gym.legalActions();
      if (k % 10 === 0) rec(`[game#${gi} k=${k}] evn=${evn} acts=${acts.length} attempts=${attempts} useSeen=${useSeen}`);
      if (!acts.length) { if (d && d.over) { rec(`[game#${gi}] OVER`); break; } await sleep(600); continue; }
      if (evn === 'chooseToUse') {
        const cardAct = acts.find(a => a.kind === 'card' && OFFENSE.some(p => String(a.desc).indexOf(p) === 0));
        if (cardAct) {
          const ucB = await evlPage(CNT_FN), hB = await evlPage(HAND_FN);
          const r = await gym.step(cardAct.id);
          attempts++;
          const info = r.info || {};
          await sleep(2500);
          const ucA = await evlPage(CNT_FN), hA = await evlPage(HAND_FN);
          const usedUp = parseInt(ucA, 10) > parseInt(ucB, 10);
          const handDown = parseInt(hA, 10) < parseInt(hB, 10);
          const ok2 = usedUp && handDown;
          inj.push({ gi, pick: cardAct.desc, uc: ucB + '->' + ucA, hand: hB + '->' + hA, ok: ok2, injected: info.injected || '-', reason: info.reason || 'ok' });
          if (ok2) useSeen++;
          rec(`[game#${gi} att${attempts}] pick=${cardAct.desc} uc:${ucB}->${ucA} hand:${hB}->${hA} 出牌=${ok2 ? '✓' : '✗'} injected=${info.injected || '-'} reason=${info.reason || 'ok'}`);
          if (useSeen > 0) break; // 出现新增样本即停（路径①）
          continue;
        }
      }
      const alt = acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0];
      await gym.step(alt.id);
    }
    if (useSeen > 0) break;
  }
  rec('=== 判定（两类落点） ===');
  inj.forEach(x => rec(JSON.stringify(x)));
  rec(`有效主动牌样本=${inj.length}，出牌成功=${useSeen}`);
  rec(useSeen > 0
    ? '[结论①] 出现 useCard 新增样本 → 主动出牌可达 → 停探针、进信号测量'
    : (inj.length >= 5 ? '[结论②] N≥5 全无新增 → 上报「headless 注入层主动出牌未检出提交」带范围，用户拍板换控制实现' : `[样本不足] 有效样本=${inj.length}<5，未达判定门槛`));
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }