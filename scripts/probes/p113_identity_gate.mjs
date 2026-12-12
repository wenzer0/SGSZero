// p113_identity_gate.mjs —— 身份模式门禁：起局 + 多事件 Q1 hook + 牌级因果 + 终局四证
// 判据：起局 >=8/10、hook 触发（chooseToUse/chooseToRespond/chooseToDiscard）、因果 >=0.8、完整局 + 四证
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N = parseInt(process.env.N || '10', 10);
const MODE = process.env.GAME_MODE || 'identity';
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const LOG = `p113_gate.${RUN}.log`;
const COLLECT = 'p113_gate.json';
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(l); };

async function evlPage(expression) {
  let list;
  try { const ac = new AbortController(); const t = setTimeout(() => ac.abort(), 8000);
    const resp = await fetch('http://127.0.0.1:' + CDP_PORT + '/json', { signal: ac.signal }); clearTimeout(t); list = await resp.json();
  } catch (e) { return 'EVL-TIMEOUT'; }
  const page = list.find(tm => tm.type === 'page' && tm.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  try { await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 8000); }); } catch (e) { return 'EVL-TIMEOUT'; }
  await sleep(400);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await Promise.race([send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 8000))]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 160);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'ok'}catch(e){return 'ERR'}})()`;
// 多事件 hook：chooseToUse / chooseToRespond / chooseToDiscard
const HOOK_FN = `(function(){try{
  if(window.__nnI) return 'already';
  window.__nnI={use:0,resp:0,disc:0,injUse:0,injResp:0,injDisc:0,picks:[],events:[]};
  var proto=lib.element.player;
  var EQ=['zhangba','qilin','guanshi','fangtian','qinglong','qinggang','chitu','dilu','zhuahuang','hanbing','cixiong','guding','renwang','tengjia','baiyin','jueying','muniu','zhuge','bagua'];
  var ATK=['nanman','wanjian','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo'];
  var DEF=['shan','tao','wuxie'];
  function nm(c,p){try{return String(lib.get.name(c,p))}catch(e){return ''}}
  function num(c,p){try{var n=lib.get.number(c,p);return (n==null)?5:n}catch(e){return 5}}
  function tagOf(c,p){try{var N=lib.get.name(c,p),n=lib.get.number(c,p),su=lib.get.suit(c,p);var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';return String(N)+(n==null?'x':n)+s}catch(e){return '?'}}
  function phi(c,p){var N=nm(c,p);var isSha=N==='sha'?1:0,isAtk=ATK.indexOf(N)>=0?1:0,isDef=DEF.indexOf(N)>=0?1:0,isEq=EQ.indexOf(N)>=0?1:0;var isOther=(!isSha&&!isAtk&&!isDef&&!isEq)?1:0;return [1,isSha,isAtk,isDef,isEq,isOther,num(c,p)/13];}
  var W=[0,0,0,0,0,0,0];
  function chooseFrom(cands, player, tag, kind){
    if(!cands.length) return null;
    var sc=[],mx=-1e9;
    for(var i=0;i<cands.length;i++){var ph=phi(cands[i],player);var v=0;for(var d=0;d<ph.length;d++)v+=W[d]*ph[d];sc.push(v);if(v>mx)mx=v;}
    var ex=[],sum=0;for(var i2=0;i2<sc.length;i2++){var e=Math.exp(sc[i2]-mx);ex.push(e);sum+=e;}
    var u=Math.random(),acc=0,idx=0;
    for(var i3=0;i3<ex.length;i3++){acc+=ex[i3]/sum;if(u<=acc){idx=i3;break;}}
    window.__nnI.picks.push(tagOf(cands[idx],player));
    return cands[idx];
  }
  function wrapEvent(name, kind){
    var orig=proto[name];
    if(!orig||orig._nnIw) return;
    var w=function(){
      var player=this, args=Array.prototype.slice.call(arguments);
      var ev=orig.apply(this,args);
      try{
        if(player===game.me&&ev&&ev.filterCard){
          window.__nnI[kind]++;
          var hs=(ev.position==='h'||!ev.position)?player.getCards('h'):player.getCards('h');
          var cands=[];
          for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i]);}catch(e){}}
          if(cands.length>=1){
            if(kind==='use'){
              var pick=chooseFrom(cands,player,'use','use');
              var solved=[];
              for(var j=0;j<cands.length;j++){try{if(lib.filter.inRange&&lib.filter.inRange(cands[j],player))solved.push(cands[j]);}catch(e){solved.push(cands[j]);}}
              ev.ai1=(function(w){return function(c){return c===pick?100:-1}})(pick);
              ev.ai2=function(){return 1};
              ev.result='ai'; _status.auto=true; window.__nnI.injUse++;
            } else if(kind==='resp'){
              var pick2=chooseFrom(cands,player,'resp','resp');
              ev.ai1=(function(w){return function(c){return c===pick2?100:-1}})(pick2);
              ev.ai2=function(){return 1};
              ev.result='ai'; _status.auto=true; window.__nnI.injResp++;
            }
          } else if(kind==='resp'){
            ev.ai1=function(){return -1}; ev.ai2=function(){return 1}; ev.result='ai'; _status.auto=true; window.__nnI.injResp++;
          }
        }
        if(player===game.me&&ev&&ev.select&&ev.select.cards){
          window.__nnI.disc++;
        }
      }catch(e){}
      return ev;
    };
    w._nnIw=true;
    proto[name]=w;
  }
  wrapEvent('chooseToUse','use');
  wrapEvent('chooseToRespond','resp');
  wrapEvent('chooseToDiscard','disc');
  // 关键：身份模式下 game.me 有自有实例方法覆盖原型 → 必须同时包装实例
  var wrapped=0;
  for(var pi=0;pi<game.players.length;pi++){
    var pl=game.players[pi];
    if(!pl) continue;
    var names=['chooseToUse','chooseToRespond','chooseToDiscard'];
    for(var wi=0;wi<names.length;wi++){
      var kk=names[wi];
      var isOwn=Object.prototype.hasOwnProperty.call(pl,kk);
      var fn=pl[kk];
      if(isOwn&&typeof fn==='function'&&!fn._nnIw){
        pl[kk]=proto[kk];  // 先指回已包装的原型
        wrapped++;
      }
    }
  }
  window.__nnI.instanceFix=wrapped;
  return 'hooked wrapped='+wrapped;
}catch(e){return 'EXC '+e.message}})()`;
const ISTAT_FN = `(function(){try{var q=window.__nnI;if(!q)return 'null';return JSON.stringify({use:q.use,resp:q.resp,disc:q.disc,injUse:q.injUse,injResp:q.injResp,injDisc:q.injDisc,picks:q.picks.slice(0,80)})}catch(e){return 'ERR'}})()`;
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,over:st?!!st.over:false,players:g&&g.players?g.players.length:-1})}catch(e){return 'ERR'}})()`;
const PROOF_FN = `(function(){try{
  var g=window.game, st=typeof _status!=='undefined'?_status:null;
  var over=st?!!st.over:false;
  var players=(g&&g.players)?g.players.map(function(p){return {seat:p.seat,name:p.name1||p.name,identity:p.identity,hp:p.hp,maxHp:p.maxHp,alive:p.alive,handCount:p.countCards?p.countCards('h'):-1};}):[];
  var me=(g&&g.me)?{name:(g.me.name1||g.me.name),identity:g.me.identity,hp:g.me.hp,seat:g.me.seat,alive:g.me.alive}:null;
  var used=[];
  if(g&&g.me&&g.me.actionHistory){for(var i=0;i<g.me.actionHistory.length;i++){var b=g.me.actionHistory[i];if(b&&b.useCard)for(var j=0;j<b.useCard.length;j++){var e=b.useCard[j];var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null);used.push(cc?(String(cc.name)+(cc.number!=null?cc.number:'')):'?');}}}
  return JSON.stringify({stOver:over, players:players, me:me, used:used.slice(0,80),
    round:(g&&g.roundNumber!=null)?g.roundNumber:null,
    aliveCount:(g&&g.players)?g.players.filter(function(x){return x.alive;}).length:-1})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;

let out = { results: [] };
try { if (fs.existsSync(COLLECT)) out = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); } catch(e){}
const save = () => { try { fs.writeFileSync(COLLECT, JSON.stringify(out)); } catch(e){} };

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p113_gate.gym.log', autoAssertHidden: false, mode: MODE });
try {
  let warmed = false;
  for (let w = 0; w < 5 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=iw${w}&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('warm timeout')), 220000))]);
      warmed = true; rec('[warm] 成功');
    } catch (e) { rec(`[warm] 失败 ${String(e.message).slice(0,40)}`); await sleep(8000); }
  }
  for (let i = 0; i < N; i++) {
    const seed = MODE.charAt(0) + 'g' + (SEED_BASE + i);
    const row = { seed, i, started: false, done: false, reason: null };
    try {
      await evlPage(SET_SEED_FN(seed));
      const obs = await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('reset timeout 220s')), 220000))
      ]);
      row.started = true; row.me = obs.name;
      row.playersAtStart = await evlPage(`(function(){try{return window.game&&game.players?game.players.length:-1}catch(e){return -1}})()`);
      rec(`[${i}] ${seed} 起局OK me=${obs.name} players=${row.playersAtStart}`);
    } catch (e) {
      row.reason = String(e.message).slice(0, 60);
      rec(`[${i}] ${seed} 起局失败 ${row.reason}`);
      out.results.push(row); save(); continue;
    }
    await evlPage(HOOK_FN);
    await evlPage(AUTO_FN);
    let over = false, lastUc = 0, lastHand = -1, lastChange = 0;
    const t0 = Date.now();
    for (let k = 0; k < 300; k++) {
      if (Date.now() - t0 > 200000) { row.reason = 'wallclock200s'; break; }
      await sleep(700);
      await evlPage(AUTO_FN);
      const s = await evlPage(SNAP_FN);
      if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') { row.reason = 'page-hang'; break; }
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (o.over) { over = true; break; }
      const prog = (o.uc || 0) !== lastUc || o.hand !== lastHand;
      if (prog) { lastChange = k; lastUc = o.uc || 0; lastHand = o.hand; }
      if (k - lastChange >= 60 && k > 8) { row.reason = 'freeze'; break; }
    }
    row.done = over;
    try { row.proof = JSON.parse(await evlPage(PROOF_FN)); } catch(e){}
    try { const q = await evlPage(ISTAT_FN); row.istat = (q && q !== 'null') ? JSON.parse(q) : null; } catch(e){}
    if (row.proof && row.istat) {
      const norm = t => String(t).replace(/[shcdn]$/, '');
      const usedN = (row.proof.used || []).map(norm);
      const picks = row.istat.picks || [];
      row.causal = { picks: picks.length, hits: picks.filter(p => usedN.indexOf(norm(p)) >= 0).length };
    }
    rec(`[${i}] ${seed} done=${row.done} hook(use=${row.istat?row.istat.use:'-'} resp=${row.istat?row.istat.resp:'-'} disc=${row.istat?row.istat.disc:'-'}) ` +
        `inj(u=${row.istat?row.istat.injUse:'-'}/r=${row.istat?row.istat.injResp:'-'}) ` +
        `causal=${row.causal?row.causal.hits+'/'+row.causal.picks:'-'} round=${row.proof?row.proof.round:'-'} ${row.reason||''}`);
    out.results.push(row); save();
  }
  const st = out.results.filter(r => r.started).length;
  const dn = out.results.filter(r => r.done).length;
  const cp = out.results.map(r => r.causal).filter(Boolean);
  const picks = cp.reduce((a,c)=>a+c.picks,0), hits = cp.reduce((a,c)=>a+c.hits,0);
  const hooks = out.results.map(r => r.istat).filter(Boolean);
  const useSum = hooks.reduce((a,h)=>a+(h.use||0),0);
  const respSum = hooks.reduce((a,h)=>a+(h.resp||0),0);
  const discSum = hooks.reduce((a,h)=>a+(h.disc||0),0);
  const injSum = hooks.reduce((a,h)=>a+(h.injUse||0)+(h.injResp||0),0);
  rec('');
  rec('===== 身份模式门禁汇总 =====');
  rec(`起局: ${st}/${out.results.length}`);
  rec(`完整局: ${dn}/${out.results.length}`);
  rec(`hook 事件计数: chooseToUse=${useSum} chooseToRespond=${respSum} chooseToDiscard=${discSum}  注入=${injSum}`);
  rec(`牌级因果: ${hits}/${picks} = ${picks ? (hits/picks).toFixed(3) : 'n/a'}`);
  out.summary = { started: st, att: out.results.length, done: dn, useSum, respSum, discSum, injSum, picks, hits,
    causalRate: picks ? hits/picks : null, mode: MODE };
  save();
  rec('saved p113_gate.json');
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }