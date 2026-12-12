// P99 件3 补测：①hook 自证(typeof useCard/_h/__hc) ②auto 对照(原生 uc 应>0) ③仅主动牌 N≥5
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100c_touse_loc2.${RUN}.step.log`;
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
const ACTIVE_PREFIX = ['shan', 'tao', 'jiu', 'wuxie']; // 响应牌排除

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100c_touse_loc2.log', autoAssertHidden: false });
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
  // hook + 自证
  const hookr = await evlPage(`(function(){try{
    window.__hc={cc:0,ct:0,ok:0,uc:0};
    if(window.ai&&ai.basic&&ai.basic.chooseCard&&!ai.basic.chooseCard._h){var g1=ai.basic.chooseCard;ai.basic.chooseCard=function(){window.__hc.cc++;return g1.apply(this,arguments);};ai.basic.chooseCard._h=1;}
    if(window.ai&&ai.basic&&ai.basic.chooseTarget&&!ai.basic.chooseTarget._h){var g2=ai.basic.chooseTarget;ai.basic.chooseTarget=function(){window.__hc.ct++;return g2.apply(this,arguments);};ai.basic.chooseTarget._h=1;}
    if(window.ui&&ui.click&&ui.click.ok&&!ui.click.ok._h){var g3=ui.click.ok;ui.click.ok=function(){window.__hc.ok++;return g3.apply(this,arguments);};ui.click.ok._h=1;}
    if(window.lib&&lib.element&&lib.element.player&&lib.element.player.useCard&&!lib.element.player.useCard._h){var g4=lib.element.player.useCard;lib.element.player.useCard=function(){window.__hc.uc++;return g4.apply(this,arguments);};lib.element.player.useCard._h=1;}
    return JSON.stringify({ucType:typeof lib.element.player.useCard, ucHooked:!!(lib.element.player.useCard&&lib.element.player.useCard._h), hcExists:!!window.__hc, ccHooked:!!(ai.basic.chooseCard&&ai.basic.chooseCard._h)});
  }catch(e){return 'ERR '+e.message}})()`);
  rec('hook自证: ' + hookr);
  // 注入段：仅主动牌，N 次
  let attempts = 0, activeInjected = 0;
  for (let k = 0; k < 60 && attempts < 12; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) { await sleep(600); continue; }
    if (evn === 'chooseToUse') {
      // 仅可主动使用的牌（排除响应牌 shan/tao/jiu/wuxie）
      const cardAct = acts.find(a => a.kind === 'card' && String(a.desc).indexOf('[取消]') !== 0 && !ACTIVE_PREFIX.some(p => String(a.desc).indexOf(p) === 0));
      if (cardAct) {
        const before = await evlPage(`(function(){try{return JSON.stringify({hand:game.me?game.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
        const r = await gym.step(cardAct.id);
        attempts++;
        const info = r.info || {};
        if (info.injected !== 'unsupported' && info.fallback !== 'cancel') activeInjected++;
        await sleep(2500);
        const after = await evlPage(`(function(){try{var ev=typeof _status!=='undefined'&&_status.event?_status.event:null;return JSON.stringify({evName:ev?ev.name:'?',step:ev?ev.step:'?',hand:game.me?game.me.getCards('h').length:-1,hc:(window.__hc?{cc:window.__hc.cc,ct:window.__hc.ct,ok:window.__hc.ok,uc:window.__hc.uc}:null)})}catch(e){return 'ERR '+e.message}})()`);
        rec(`[att${attempts}] pick=${cardAct.desc}(主动) before=${before} injected=${info.injected||'-'} fb=${info.fallback||'-'} reason=${info.reason||'ok'} after2.5s=${after}`);
        continue;
      }
    }
    const alt = acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0];
    await gym.step(alt.id);
  }
  const hcNow = await evlPage(`(function(){try{return JSON.stringify(window.__hc||null)}catch(e){return 'ERR'}})()`);
  rec('注入段结束 hc: ' + hcNow + '（尝试数=' + attempts + '，activeInjected=' + activeInjected + '）');
  // auto 对照：原生 AI 打几个决策，读 uc 是否增长
  rec('--- auto 对照开始（引擎原生 AI） ---');
  const uc0 = await evlPage(`(function(){try{return JSON.stringify({uc:window.__hc?window.__hc.uc:null})}catch(e){return 'ERR'}})()`);
  await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;}catch(e){}return ''})()`);
  await sleep(12000); // 引擎 auto 自走约 12s（原生 ai1/ai2 打牌）
  const uc1 = await evlPage(`(function(){try{return JSON.stringify({uc:window.__hc?window.__hc.uc:null,oc:window.__hc?window.__hc.ok:null,ce:window.__hc?window.__hc.cc:null})}catch(e){return 'ERR'}})()`);
  rec('auto对照 uc before=' + uc0 + ' after12s=' + uc1);
  await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
  const fhc = await evlPage(`(function(){try{return JSON.stringify(window.__hc||null)}catch(e){return 'ERR'}})()`);
  rec('final hc: ' + fhc);
  // 判定
  let ucFinal = 0; try { const o = JSON.parse(fhc); ucFinal = o.uc || 0; } catch(e){}
  rec('[conclusion] ' + (ucFinal > 0 ? 'uc>0：断点不成立，continue 查（use 有发生）' : 'uc=0：结合 auto 对照判定（见上 auto对照行）'));
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }