// p100i_policy_arms.mjs —— Q2 整局固定策略对比 v2（P99 Q2 件2 判据 + 件1 sham 归因修正）
// 臂：A=进攻优先 / B=防御过优先 / SHAM=同款 hook 但 ai1 复制引擎原选择（插管不动方向盘）/ BASE=auto 基线
// 逐局落盘 injects/cancels/attackPicks/defPicks 计数；sham≈BASE 才允许用 A/B vs BASE 判策略效应。
// 判据：sham≈BASE（CI 重叠）且 A/B 差 BASE ≥10pt 且 CI 不跨 0 → 策略信号存在；
//       sham 也低 BASE 12-15pt → 注入覆盖削弱为主因，带范围上报；injects≈0 → 注入未生效先修注入。
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100i_policy.${RUN}.step.log`;
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };
async function evlPage(expression) {
  let list;
  try {
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 6000);
    const resp = await fetch('http://127.0.0.1:' + CDP_PORT + '/json', { signal: ac.signal });
    clearTimeout(t);
    list = await resp.json();
  } catch (e) { return 'EVL-TIMEOUT'; }
  const page = list.find(tm => tm.type === 'page' && tm.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  try { await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); }); } catch (e) { return 'EVL-TIMEOUT'; }
  await sleep(500);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await Promise.race([
    send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 5000))
  ]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 200);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zAlive=g.zhu.isAlive(); v=(g.me===g.zhu)?zAlive:!zAlive;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:over,victory:v})}catch(e){return 'ERR '+e.message}})()`;
// 计数快照：每局 done 时读取注入统计（injects/cancels/attackPicks/defPicks/chooseToUseCalls）
const COUNTS_FN = `(function(){try{var p=window.__nnPol;return JSON.stringify({calls:p?p.chooseToUseCalls:null,injects:p?p.injects:0,cancels:p?p.cancels:0,attackPicks:p?p.attackPicks:0,defPicks:p?p.defPicks:0,pickTags:p?p.pickTags:null,hook:window.__nnPolHook?'y':'n'})}catch(e){return 'ERR '+e.message}})()`;
function makeHook(mode) {
  return `(function(){try{
    if(window.__nnPolHook && window.__nnPolHookMode===${JSON.stringify(mode)}) return 'already';
    var proto = lib.element.player;
    window.__nnPol = { chooseToUseCalls:0, injects:0, cancels:0, attackPicks:0, defPicks:0, pickTags:[] };
    window.__nnPolHook = true; window.__nnPolHookMode = ${JSON.stringify(mode)};
    var mode = ${JSON.stringify(mode)};
    var ATK_TRICKS = ['nanman','wanzhuang','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo','zhuman','qice','jieying'];
    var DEF_TRICKS = ['wuxie','taoyuan','wugukai'];
    function nameOf(c,p){ try{ return String(lib.get.name(c,p)); }catch(e){ return ''; } }
    function tagOf(c,p){ try{ var nm=lib.get.name(c,p); var num=lib.get.number(c,p); var su=lib.get.suit(c,p); var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n'; return String(nm)+(num===null?'x':num)+s; }catch(e){ return '?'; } }
    function scoreFor(nm){
      if(nm==='sha') return 3;
      if(nm==='huogong'||nm==='juedou') return 3;
      if(ATK_TRICKS.indexOf(nm)>=0) return 2;
      if(nm==='shan'||nm==='tao') return -3;
      if(DEF_TRICKS.indexOf(nm)>=0) return -3;
      return 0;
    }
    function pickFor(cands, player){
      var best=null, bestScore=-999;
      for(var i=0;i<cands.length;i++){
        var nm=nameOf(cands[i],player);
        var s= mode==='A' ? scoreFor(nm) : -scoreFor(nm);
        if(s>bestScore){ bestScore=s; best=cands[i]; }
      }
      return best;
    }
    var makeWrap = function(orig, armMode){
      return function(){
        var args = Array.prototype.slice.call(arguments);
        var player = this;
        var ev = orig.apply(this, args);
        window.__nnPol.chooseToUseCalls++;
        if (player === game.me && ev && ev.filterCard) {
          try {
            var hs = player.getCards('h');
            var cands = [];
            for (var i = 0; i < hs.length; i++) { try { if (ev.filterCard(hs[i], player)) cands.push(hs[i]); } catch(e){} }
            if (cands.length >= 1) {
              if (armMode === 'SHAM') {
                // 【yoked sham】插管不动方向盘，但走完整注入链：
                // 不改 ev.ai1（保留引擎原生评分函数），显式设 result='ai' + _status.auto，
                // 使引擎经与 A/B 完全相同的 ai 分支（ai.basic.chooseCard(ai1) → ui.click.ok()）出牌。
                // 因而可排除「注入覆盖引擎选牌」与「注入链本身削弱」两个混淆项。
                var hasAtk=false, hasDef=false;
                for (var j=0;j<cands.length;j++){ var nm0=nameOf(cands[j],player);
                  if(nm0==='sha'||ATK_TRICKS.indexOf(nm0)>=0) hasAtk=true;
                  else if(nm0==='shan'||nm0==='tao'||DEF_TRICKS.indexOf(nm0)>=0) hasDef=true; }
                if(hasAtk) window.__nnPol.attackPicks++;
                if(hasDef) window.__nnPol.defPicks++;
                if (!ev.ai2) ev.ai2 = function(){ return 1; };
                ev.result = 'ai';
                _status.auto = true;
                window.__nnPol.injects++;
              } else {
                var pick = pickFor(cands, player);
                if (pick) {
                  var nm = nameOf(pick, player);
                  if(nm==='sha'||ATK_TRICKS.indexOf(nm)>=0) window.__nnPol.attackPicks++;
                  else if(nm==='shan'||nm==='tao'||DEF_TRICKS.indexOf(nm)>=0) window.__nnPol.defPicks++;
                  window.__nnPol.pickTags.push(tagOf(pick, player));
                  ev.ai1 = (function(w){ return function(c){ return c === w ? 100 : -1; }; })(pick);
                  ev.ai2 = function(){ return 1; };
                  ev.result = 'ai';
                  _status.auto = true;
                  window.__nnPol.injects++;
                }
              }
            } else if (ev.forceOff === true && armMode !== 'SHAM') {
              ev.ai1 = function(){ return -1; };
              ev.ai2 = function(){ return 1; };
              ev.result = 'ai';
              _status.auto = true;
              window.__nnPol.cancels++;
            }
          } catch(e){}
        }
        return ev;
      };
    };
    proto.chooseToUse = makeWrap(proto.chooseToUse, mode);
    for (var pi = 0; pi < game.players.length; pi++) {
      var pl = game.players[pi];
      if (pl && typeof pl.chooseToUse === 'function' && !pl._nnPolWrapped) { pl.chooseToUse = makeWrap(pl.chooseToUse, mode); pl._nnPolWrapped = true; }
    }
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const AUTO_ONLY_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
// P100h 验证过的双管种子：localStorage override 写一遍 + reset URL 带 seed&唯一 v
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'seed:'+localStorage.getItem('__nn_seed_override')}catch(e){return 'ERR '+e.message}})()`;
// 起手状态指纹 F：me 武将 + 手牌 tag 排序（W = seed|me|F 三元组配对键）
const F_FN = `(function(){try{var g=window.game,p=g&&g.me;if(!p)return '{}';var hs=p.getCards?p.getCards('h'):[];var tags=[];for(var i=0;i<hs.length;i++){try{var nm=lib.get.name(hs[i],p),num=lib.get.number(hs[i],p),su=lib.get.suit(hs[i],p);var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';tags.push(String(nm)+(num===null?'x':num)+s)}catch(e){}}tags.sort();return JSON.stringify({me:p.name1||p.name,hand:tags.join(','),n:tags.length})}catch(e){return '{}'}})()`;

const ARM = (process.env.ARM || 'A').toUpperCase();  // A / B / SHAM / BASE
const N = parseInt(process.env.N || '30', 10);
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const COLLECT = 'p100i_policy.' + ARM + '.json';
let records = [];
try { if (fs.existsSync(COLLECT)) { const c = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); records = c.records || []; rec(`[resume] 读回 ${records.length} 局`); } } catch(e){}
const saveCollect = () => { try { fs.writeFileSync(COLLECT, JSON.stringify({ records })); } catch(e){} };

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100i_policy.log', autoAssertHidden: false });
try {
  let warmed = false;
  for (let w = 0; w < 10 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=warm${w}&v=${Date.now()}` }),
        new Promise((res, rej) => setTimeout(() => rej(new Error('warm reset timeout 260s')), 260000))
      ]);
      rec(`[${ARM}] 热身轮 ${w} 成功`);
      warmed = true;
    } catch (e) {
      rec(`[${ARM}] 热身轮 ${w} 失败(${String(e.message).slice(0, 60)})，等待后重试`);
      await sleep(12000);
    }
  }
  const mine = records.filter(r => r.arm === ARM).length;
  rec(`[${ARM}] 已有 ${mine} 局，目标 ${N} 局`);
  for (let gi = mine; gi < N; gi++) {
    if (ARM === 'A' || ARM === 'B' || ARM === 'SHAM') {
      if ((records.filter(r => r.arm === ARM).length + gi - mine) % 3 === 2) { /* 节流提示 */ }
    }
    const seed = 'p' + (gi + SEED_BASE);
    let failStreak = 0;
    let obs;
    try {
      // 双管种子（照抄 p100h 验证过的做法）：先写 localStorage override，再 reset 带 seed + 唯一 v
      await evlPage(SET_SEED_FN(seed));
      obs = await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${gi}` }),
        new Promise((res, rej) => setTimeout(() => rej(new Error('reset wallclock 260s')), 260000))
      ]);
    } catch (e) {
      rec(`[${ARM}#${gi}] reset 失败(${String(e.message).slice(0, 50)})`);
      failStreak++;
      if (failStreak >= 3) { rec(`[${ARM}#${gi}] 连续 reset 失败 3 次，跳过该 seed`); failStreak = 0; continue; }
      try { await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`); } catch(e2){}
      await sleep(8000);
      gi--;
      continue;
    }
    rec(`[${ARM}#${gi}] me=${obs.name}`);
    let inGameHand = -1;
    for (let i = 0; i < 30; i++) {
      const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
      let o = {}; try { o = JSON.parse(nm); } catch(e){}
      if ((o.hand || 0) > 0 && o.me) { inGameHand = o.hand; break; }
      await sleep(1300);
    }
    // 局初抓起手指纹 F（W 三元组配对键的一半：me 武将 + 起手牌），存入页面供 done 时取
    try {
      const fRaw = await evlPage(F_FN);
      await evlPage(`(function(){try{window.__nnStartF=${JSON.stringify(fRaw && fRaw !== '{}' ? JSON.parse(fRaw) : null)};}catch(e){}})()`);
    } catch(e){}
    if (ARM === 'BASE') {
      await evlPage(AUTO_ONLY_FN);
    } else {
      await evlPage(makeHook(ARM));
      await evlPage(AUTO_ONLY_FN);
    }
    let over = false, uc0 = 0;
    const s0 = await evlPage(SNAP_FN); try { uc0 = JSON.parse(s0).uc; } catch(e){}
    let lastUc = uc0, lastHand = (typeof inGameHand !== 'undefined' ? inGameHand : -1), lastChange = 0, streak = 0;
    const tWall = Date.now();
    for (let k = 0; k < 150; k++) {
      if (Date.now() - tWall > 120000) { rec(`[${ARM}#${gi} t=${k}s 墙钟120s 判弃]`); break; }
      await sleep(500);
      if (ARM !== 'BASE') await evlPage(AUTO_ONLY_FN);
      const s = await evlPage(SNAP_FN);
      if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') { streak++; if (streak >= 1) { rec(`[${ARM}#${gi} t=${k}s 页面挂死 丢弃]`); break; } continue; }
      streak = 0;
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (o.over) { over = true; let eo = o;
        let c = {}; try { const cs = await evlPage(COUNTS_FN); c = JSON.parse(cs); } catch(e){}
        // 起手指纹（牌局结束读不到手牌了，故用局初抓到的 F：开局 __nnF 由 hook 前抓取）
        let F = null; try { const fs0 = await evlPage(`(function(){try{return window.__nnStartF?JSON.stringify(window.__nnStartF):'null'}catch(e){return 'null'}})()`); if (fs0 && fs0 !== 'null') F = JSON.parse(fs0); } catch(e){}
        const r = { arm: ARM, seed, me: obs.name, done: true, victory: eo.victory, uc: eo.uc || 0, hand: eo.hand,
          injects: c.injects ?? null, cancels: c.cancels ?? null, attackPicks: c.attackPicks ?? null, defPicks: c.defPicks ?? null, hook: c.hook ?? null,
          startMe: F ? F.me : null, startHand: F ? F.hand : null, w: (seed + '|' + (F ? F.me : obs.name) + '|' + (F ? F.hand : '')) };
        records.push(r); saveCollect();
        rec(`[${ARM}#${gi}] done victory=${eo.victory} uc=${eo.uc} hand=${eo.hand} inj=${c.injects} can=${c.cancels} atk=${c.attackPicks} def=${c.defPicks} W=${r.w.slice(0, 60)}`);
        break; }
      const progressed = (o.uc || 0) !== lastUc || o.hand !== lastHand;
      if (progressed) lastChange = k;
      if (k - lastChange >= 40 && !progressed && k > 5) {
        const dump = await evlPage(`(function(){try{var g=window.game,st=typeof _status!=='undefined'?_status:null;var ch=[];var e=st?st.event:null,n=0;while(e&&n<6){ch.push(e.name||'?');e=e.parent;n++;}return JSON.stringify({hook:window.__nnPolHook?'y':'n',calls:window.__nnPol?window.__nnPol.chooseToUseCalls:null,injs:window.__nnPol?window.__nnPol.injects:null,players:g.players?g.players.length:-1,me:g.me?(g.me.name1||g.me.name):null,hand:g.me&&g.me.getCards?g.me.getCards('h').length:-1,over:st?!!st.over:false,ev:st&&st.event?st.event.name:'none',chain:ch})}catch(e){return 'ERR '+e.message}})()`);
        rec(`[${ARM}#${gi} t=${k}s 冻结dump] ${dump}`);
        break;
      }
      lastUc = o.uc || 0; lastHand = o.hand;
    }
  }
  // 统计本臂（含注入计数汇总）
  const my = records.filter(r => r.arm === ARM && r.done);
  const wins = my.filter(r => r.victory === true).length;
  const losses = my.filter(r => r.victory === false).length;
  const p = my.length ? wins / my.length : 0;
  const z = 1.96, n = my.length;
  let ci = 'n=0';
  if (n > 0) {
    const denom = 1 + z * z / n;
    const center = (p + z * z / (2 * n)) / denom;
    const half = z * Math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom;
    ci = (center - half).toFixed(3) + '..' + (center + half).toFixed(3);
  }
  const sum = arr => { const v = arr.filter(x => x != null); return v.length ? Math.round(v.reduce((a,b)=>a+b,0) * 10) / 10 : null; };
  const mean = arr => { const v = arr.filter(x => x != null); return v.length ? (v.reduce((a,b)=>a+b,0)/v.length).toFixed(2) : null; };
  rec(`=== ${ARM} 统计 === 局=${my.length} 胜=${wins} 负=${losses} 胜率=${p.toFixed(3)} CI95=${ci}`);
  rec(`--- ${ARM} 注入计数 === inj均值=${mean(my.map(r=>r.injects))} (总${sum(my.map(r=>r.injects))}) can均值=${mean(my.map(r=>r.cancels))} atk均值=${mean(my.map(r=>r.attackPicks))} def均值=${mean(my.map(r=>r.defPicks))}`);
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }