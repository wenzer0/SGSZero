// P99 件2 双臂v2：对照臂(auto无hook基线) + 因果臂(hook固定牌X → useCard桶牌级命中率)
// v2 改动：每臂收集满3个有效局(over=true)，卡死局(over=false)丢弃自动重跑(每臂至多2次重试)；
// conclusion 严格按用户判据三档：基线成立且命中率≥0.80→接口可用进Q2 / 命中率≈1/|hand|随机→关闭上报 / 样本不足→补跑。
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100g_twoarms.${RUN}.step.log`;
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
// 页面侧 cardTag + useCard 桶牌 tag 集合（bot.js usedCardsOf 同款）
const TAGS_FN = `(function(){try{
  var p=window.game&&game.me, out=[];
  function su(su){if(su==='spade')return 's';if(su==='heart')return 'h';if(su==='club')return 'c';if(su==='diamond')return 'd';if(su==='none')return 'n';return '';}
  function tag(c){ try{ var nm=lib.get.name(c,p); var num=lib.get.number(c,p); var s=su(lib.get.suit(c,p)); return String(nm)+(num===null?'x':num)+s; }catch(e){ return String(c&&c.nodeName||'?'); } }
  if(p&&Array.isArray(p.actionHistory)){ for(var i=0;i<p.actionHistory.length;i++){ var b=p.actionHistory[i]; if(b&&b.useCard){ for(var j=0;j<b.useCard.length;j++){ var h=b.useCard[j]; if(h&&h.card) out.push(tag(h.card)); } } } }
  return JSON.stringify(out);
}catch(e){return 'ERR '+e.message}})()`;
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:st?!!st.over:false})}catch(e){return 'ERR '+e.message}})()`;
const HOOK_SCRIPT = `(function(){try{
  if(window.__nnIfaceHook) return 'already';
  var proto = lib.element.player;
  window.__nnIface = { chooseToUseCalls: 0, injected: 0, pickTags: [] };
  var makeWrap = function(orig){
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
            var nm=lib.get.name(pick,player); var num=lib.get.number(pick,player); var su=lib.get.suit(pick,player);
            var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':su==='none'?'n':'';
            var theTag=String(nm)+(num===null?'x':num)+s;
            window.__nnIface.pickTags.push(theTag);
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
  proto.chooseToUse = makeWrap(proto.chooseToUse);
  var g = game;
  for (var pi = 0; pi < g.players.length; pi++) {
    var p = g.players[pi];
    if (p && typeof p.chooseToUse === 'function' && !p._nnIfaceWrapped) { p.chooseToUse = makeWrap(p.chooseToUse); p._nnIfaceWrapped = true; }
  }
  return 'hooked';
}catch(e){return 'EXC '+e.message}})()`;
const RESUME_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=typeof _status!=='undefined'&&_status.event?_status.event:null;if(ev&&typeof ev.switchToAuto==='function'){try{ev.switchToAuto();}catch(e){}}if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
// 纯解除暂停版本（不调用 switchToAuto）：对照臂「引擎自玩」用 —— 引擎 native auto 自己决策
const AUTO_ONLY_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100g_twoarms.log', autoAssertHidden: false });
// 跨多次 bash 调用续跑：有效局结果持久化到 collect 文件，重跑时读回
const COLLECT = 'p100g_collect.json';
let armCtrl = [], armCausal = [];
try { if (fs.existsSync(COLLECT)) { const c = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); armCtrl = c.ctrl || []; armCausal = c.causal || []; rec(`[resume] 读回 对照=${armCtrl.length} 因果=${armCausal.length}`); } } catch(e){}
const saveCollect = () => { try { fs.writeFileSync(COLLECT, JSON.stringify({ ctrl: armCtrl, causal: armCausal })); } catch(e){} };
const MAX_RETRY = 8; // 每臂最多 8 次冻结重试（headless 冻结率约 50%，3 有效局需 5-8 次尝试）
async function runOne(arm) {
  let ok = arm === '对照' ? armCtrl.length : armCausal.length, retries = 0;
  while (ok < 3) {
    if (retries >= MAX_RETRY && ok < 3) { rec(`[${arm}] 已达重试上限，有效样本=${ok}/3，暂停（下轮续跑）`); break; }
    const obs = await gym.reset();
    rec(`[${arm}#r${ok}] me=${obs.name}`);
    let inGame = false;
    for (let i = 0; i < 30; i++) {
      const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
      let o = {}; try { o = JSON.parse(nm); } catch(e){}
      const evName = await evlPage(`(function(){try{var st=typeof _status!=='undefined'?_status:null;return st&&st.event?st.event.name:'?'}})()`);
      if ((o.hand || 0) > 0 && o.me) { rec(`[${arm}#r${ok}] in-game ${nm}`); inGame = true; break; }
      if (evName.indexOf('choose') === 0) { await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=true;var ev=_status.event;if(ev&&ev.switchToAuto)ev.switchToAuto();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`); }
      await sleep(1300);
    }
    if (!inGame) { await evlPage(AUTO_ONLY_FN); }
    if (arm === '因果') {
      // 因果臂（v1 实证路径）：reset 后接管 → 装 hook(创建时写 ai1/ai2/result) → 解除暂停
      await evlPage(`(function(){try{if(typeof _status!=='undefined')_status.auto=false;}catch(e){}return ''})()`);
      await evlPage(HOOK_SCRIPT);
      await evlPage(RESUME_FN);
    } else {
      // 对照臂：不接管，引擎原生 auto 自玩（用户原意「auto=true 不装 hook 记 uc/完整局」）
      await evlPage(AUTO_ONLY_FN);
    }
    let over = false, uc0 = 0;
    const s0 = await evlPage(SNAP_FN); try { uc0 = JSON.parse(s0).uc; } catch(e){}
    let lastUc = uc0, lastHand = -1, lastRound = -1, lastKick = -99, lastChange = 0;
    let frozen = false;
    for (let k = 0; k < 75; k++) {
      await sleep(1000);
      const s = await evlPage(SNAP_FN);
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (o.over) { over = true; break; }
      const progressed = (o.uc || 0) !== lastUc || o.hand !== lastHand || o.round !== lastRound;
      if (progressed) lastChange = k;
      // 每 10s 无进展 → re-kick（对照用纯 resume，因果用 switchToAuto 版）
      if (k - lastChange >= 10 && k - lastKick >= 10) {
        lastKick = k;
        rec(`[${arm}#r${ok} t=${k}s re-kick]`);
        await evlPage(arm === '因果' ? RESUME_FN : AUTO_ONLY_FN);
      }
      // 自上次进展起满 40s 仍无任何变化 → 真冻结，丢弃重跑
      if (k - lastChange >= 40 && !progressed) {
        frozen = true;
        rec(`[${arm}#r${ok} t=${k}s 真冻结(自进展${lastChange}s起40s无变化) 丢弃]`);
        break;
      }
      lastUc = o.uc || 0; lastHand = o.hand; lastRound = o.round;
      if (k % 15 === 0) rec(`[${arm}#r${ok} t=${k}s] ${s}`);
    }
    const sEnd = await evlPage(SNAP_FN);
    let eo = {}; try { eo = JSON.parse(sEnd); } catch(e){}
    const ucUp = (eo.uc || 0) > uc0;
    if (!over || !ucUp) { retries++; rec(`[${arm}#r${ok}] 无效样本(over=${over} ucUp=${ucUp}) 丢弃重跑 retries=${retries}`); continue; }
    if (arm === '对照') {
      armCtrl.push({ n: ok, uc: uc0 + '->' + (eo.uc || 0), over, ucUp });
      rec(`[对照#${ok}] uc:${uc0}->${eo.uc} over=${over} 完整局=${over && ucUp}`);
    } else {
      const tags = await evlPage(TAGS_FN);
      const iface = await evlPage(`(function(){try{return JSON.stringify(window.__nnIface)}catch(e){return '{}'}})()`);
      let tf = []; try { tf = JSON.parse(tags); } catch(e){}
      let ii = {}; try { ii = JSON.parse(iface); } catch(e){}
      const pickSet = ii.pickTags || [];
      let hit = 0;
      for (const t of pickSet) if (tf.includes(t)) hit++;
      const rate = pickSet.length ? hit / pickSet.length : 0;
      armCausal.push({ n: ok, uc: uc0 + '->' + (eo.uc || 0), over, injected: ii.injected || 0, pickN: pickSet.length, hit, rate });
      rec(`[因果#${ok}] uc:${uc0}->${eo.uc} over=${over} injected=${ii.injected || 0} pickN=${pickSet.length} hit=${hit} 命中率=${rate.toFixed(2)}`);
    }
    saveCollect();
    ok++;
  }
}
try {
  const only = (process.env.ARM || 'all').trim();
  const targets = only === 'all' ? ['对照', '因果'] : [only];
  if (targets.includes('对照')) {
    await runOne('对照');
    rec('=== 对照臂基线 ===');
    armCtrl.forEach(x => rec(JSON.stringify(x)));
    const ctrlBase = armCtrl.length >= 3 && armCtrl.every(x => x.ucUp && x.over);
    rec('对照臂基线成立（3 局全 uc 增+完整局）: ' + ctrlBase);
  }
  if (targets.includes('因果')) {
    await runOne('因果');
    rec('=== 因果臂命中率 ===');
    armCausal.forEach(x => rec(JSON.stringify(x)));
  }
  const causalN = armCausal.reduce((s, x) => s + (x.pickN || 0), 0);
  const causalHit = armCausal.reduce((s, x) => s + (x.hit || 0), 0);
  const rate = causalN ? causalHit / causalN : 0;
  const ctrlBase = armCtrl.length >= 3 && armCtrl.every(x => x.ucUp && x.over);
  const causalDone = armCausal.filter(x => x.pickN > 0).length >= 3;
  if (causalN > 0) rec(`因果臂总注入=${causalN} 命中=${causalHit} 命中率=${rate.toFixed(2)}`);
  if (ctrlBase && causalDone) {
    // 用户判据三档；随机基线 ≈1/|hand|（hand 4-8，≈0.12-0.25）
    if (rate >= 0.80) rec('[conclusion] 对照基线成立 且 命中率=' + rate.toFixed(2) + '≥80% → 接口可用，接学习策略进 Q2');
    else if (rate < 0.5) rec('[conclusion] 命中率=' + rate.toFixed(2) + '≈1/|hand|随机 → hook 写了选择但引擎不消费 → 带范围关闭接口，上报用户拍板');
    else rec('[conclusion] 命中率=' + rate.toFixed(2) + ' 介于 0.5-0.8 灰区 → 样本不足，需补跑');
  } else {
    rec('[进度] 对照=' + armCtrl.length + '/3 因果=' + armCausal.filter(x => x.pickN > 0).length + '/3，未达判定样本，续跑');
  }
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }