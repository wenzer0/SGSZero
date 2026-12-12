// p100h_seed_probe.mjs —— 单 seed 连续 n 次 reset，统计 me/F 复现率（评估固定种子确定性）
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100h_seed.${RUN}.step.log`;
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
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 300);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:over})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_ONLY_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'ok'}catch(e){return 'ERR '+e.message}})()`;
const SEED = process.env.SEED || 's9';
const N = parseInt(process.env.N || '4', 10);
const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100h_seed.log', autoAssertHidden: false });
try {
  const runs = [];
  for (let i = 0; i < N; i++) {
    await evlPage(SET_SEED_FN(SEED));
    const obs = await gym.reset();
    let inGame = false;
    for (let j = 0; j < 30; j++) {
      const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
      let o = {}; try { o = JSON.parse(nm); } catch(e){}
      if ((o.hand || 0) > 0 && o.me) { inGame = true; break; }
      await sleep(1300);
    }
    if (!inGame) await evlPage(AUTO_ONLY_FN);
    await evlPage(AUTO_ONLY_FN);
    // 采样首个 chooseToUse 的 F——直接用事件上下文采样（同 p100h 的 F 定义）
    const s0 = await evlPage(`(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;if(!p)return '{}';function su(su){if(su==='spade')return 's';if(su==='heart')return 'h';if(su==='club')return 'c';if(su==='diamond')return 'd';if(su==='none')return 'n';return '';}function tag(c){try{var nm=lib.get.name(c,p);var num=lib.get.number(c,p);var s=su(lib.get.suit(c,p));return String(nm)+(num===null?'x':num)+s;}catch(e){return '?'}}var hs=p.getCards('h').map(function(c){return tag(c)}).sort();var others=g.players.filter(function(x){return x!==p}).map(function(x){return (x.name1||x.name)+':'+(x.countCards?x.countCards('h'):-1)}).sort();var top=st&&st.event;var phases=[];var e=top;var n2=0;while(e&&n2<8){if(typeof e.name==='string'&&e.name.indexOf('phase')!==-1)phases.push(e.name);e=e.parent;n2++;}var role=(g.zhu&&p===g.zhu)?'zhu':'fan';return JSON.stringify({role:role,round:g.roundNumber!=null?g.roundNumber:null,phase:phases.join('>')||'?',hand:hs,others:others,me:p.name1||p.name});}catch(e){return 'ERR '+e.message}})()`);
    let o = {}; try { o = JSON.parse(s0); } catch(e){}
    let over = false;
    for (let k = 0; k < 40; k++) {
      await sleep(1000);
      const s = await evlPage(SNAP_FN);
      let oo = {}; try { oo = JSON.parse(s); } catch(e){}
      if (oo.over) { over = true; break; }
      if (k % 15 === 12) await evlPage(AUTO_ONLY_FN);
    }
    runs.push({ i, me: obs.name, Fme: o.me, Fhand: o.hand ? o.hand.join(',') : null, roles: o.role, over });
    rec(`[run#${i}] me=${obs.name} Fme=${o.me} role=${o.role} over=${over} hand=${o.hand ? o.hand.join(',') : '?'}`);
  }
  // 统计 F 复现（me + hand + round + phase + others 全等）
  const fullF = runs.map(r => JSON.stringify({ me: r.me, Fme: r.Fme, Fhand: r.Fhand, roles: r.roles }));
  const byF = {};
  for (const f of fullF) byF[f] = (byF[f] || 0) + 1;
  rec(`=== seed=${SEED} N=${N} ===`);
  rec(`runs: ${runs.map(r => (r.Fme || r.me) + (r.over ? '✓' : '✗')).join(', ')}`);
  rec(`唯一完整F(me+hand+round+phase+others): ${Object.keys(byF).length}/${N}`);
  Object.entries(byF).forEach(([f, c]) => rec(`  F×${c}: ${f.slice(0, 110)}`));
  // 仅 me+role 复现率（武将锁定的底线）
  const meSet = new Set(runs.map(r => r.Fme || r.me));
  rec(`唯一武将(me): ${meSet.size}/${N} ${[...meSet].join(',')}`);
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }