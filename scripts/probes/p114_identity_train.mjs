// p114_identity_train.mjs —— 身份模式训练档
// 口径修正（P113 裁定）：
//   1) 逐次配对因果（注入牌 → 下一次实际 useCard 是否同牌），并同时报集合交集口径
//   2) policy 输入只含 me 可见信息：own 手牌 / own hp / 公开手牌数 / round / 自己身份；显式不使用他人 identity
// 管线：9 实例并行 + 线性 φ(7维) 可训练 + REINFORCE(整局 ±1) + 共享 w 聚合
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const INSTANCE = parseInt(process.env.INSTANCE_ID || '1', 10);
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N = parseInt(process.env.N_GAMES || '23', 10);
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10);
const MODE = process.env.MODE || 'train';   // train | eval
const ARM = process.env.ARM || 'trained';
const LR = parseFloat(process.env.LR || '0.05');
const TEMP = parseFloat(process.env.TEMP || '1.0');
const SYNC_EVERY = parseInt(process.env.SYNC_EVERY || '5', 10);
const GAME_MODE = 'identity';
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const LOG = `p114_${MODE}_${ARM}_i${INSTANCE}.log`;
const COLLECT = `p114_${MODE}_${ARM}_i${INSTANCE}.json`;
const SHARED = 'p114_shared_w.json';
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(`[i${INSTANCE}] ` + l); };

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
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,over:st?!!st.over:false})}catch(e){return 'ERR'}})()`;
const PROOF_FN = `(function(){try{
  var g=window.game, st=typeof _status!=='undefined'?_status:null;
  var over=st?!!st.over:false;
  var me=(g&&g.me)?{name:(g.me.name1||g.me.name),identity:g.me.identity,hp:g.me.hp,seat:g.me.seat,alive:g.me.alive}:null;
  var others=(g&&g.players)?g.players.filter(function(p){return p!==g.me;}).map(function(p){return {seat:p.seat,hp:p.hp,handCount:p.countCards?p.countCards('h'):-1,alive:p.alive};}):[];
  var used=[];
  if(g&&g.me&&g.me.actionHistory){for(var i=0;i<g.me.actionHistory.length;i++){var b=g.me.actionHistory[i];if(b&&b.useCard)for(var j=0;j<b.useCard.length;j++){var e=b.useCard[j];var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null);used.push(cc?(String(cc.name)+(cc.number!=null?cc.number:'')):'?');}}}
  return JSON.stringify({stOver:over, me:me, others:others, used:used.slice(0,120),
    round:(g&&g.roundNumber!=null)?g.roundNumber:null,
    aliveCount:(g&&g.players)?g.players.filter(function(x){return x.alive;}).length:-1,
    winner:(g&&g.me&&g.gameOver)?null:null})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;

// 多事件 hook（含实例方法修正）+ 可训练 w + 逐次配对因果
function makeHook(wArr, temp, explore) {
  return `(function(){try{
    if(window.__nnI){
      window.__nnW=${JSON.stringify(wArr)}; window.__nnT=${temp}; window.__nnE=${explore};
      return 'updated';
    }
    window.__nnI={use:0,resp:0,disc:0,injUse:0,injResp:0,picks:[],log:[],pairs:[],pairsResp:[],
                  pending:null,instFix:0,idLeak:0,overArg:null};
    // ① victory 口径：hook game.over，取引擎阵营结算参数（true=me胜 / false=me负 / '平局'）
    try{
      if(!game.__nnOverHook){
        var _origOver=game.over;
        game.over=function(arg){
          try{ window.__nnI.overArg=(arg===true)?'win':((arg===false)?'lose':String(arg)); }catch(e){}
          return _origOver.apply(this,arguments);
        };
        game.__nnOverHook=true;
      }
    }catch(e){}
    window.__nnW=${JSON.stringify(wArr)}; window.__nnT=${temp}; window.__nnE=${explore};
    var proto=lib.element.player;
    var EQ=['zhangba','qilin','guanshi','fangtian','qinglong','qinggang','chitu','dilu','zhuahuang','hanbing','cixiong','guding','renwang','tengjia','baiyin','jueying','muniu','zhuge','bagua'];
    var ATK=['nanman','wanjian','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo'];
    var DEF=['shan','tao','wuxie'];
    function nm(c,p){try{return String(lib.get.name(c,p))}catch(e){return ''}}
    function num(c,p){try{var n=lib.get.number(c,p);return (n==null)?5:n}catch(e){return 5}}
    function tagOf(c,p){try{var N=lib.get.name(c,p),n=lib.get.number(c,p),su=lib.get.suit(c,p);var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';return String(N)+(n==null?'x':n)+s}catch(e){return '?'}}
    function tagNoSuit(c,p){try{return String(lib.get.name(c,p))+(lib.get.number(c,p)==null?'':lib.get.number(c,p));}catch(e){return '?'}}
    // φ：只用 me 可见信息（own 手牌 7 维；不含他人 identity）
    function phi(c,p){var N=nm(c,p);var isSha=N==='sha'?1:0,isAtk=ATK.indexOf(N)>=0?1:0,
      isDef=DEF.indexOf(N)>=0?1:0,isEq=EQ.indexOf(N)>=0?1:0;
      var isOther=(!isSha&&!isAtk&&!isDef&&!isEq)?1:0;return [1,isSha,isAtk,isDef,isEq,isOther,num(c,p)/13];}
    var s=${987654321 + INSTANCE * 7919}; function rnd(){s=(s*1664525+1013904223)>>>0;return s/4294967296;}
    // 逐次配对：检查上一次注入是否在最近一次 useCard 中出现
    function checkPending(player){
      var pend=window.__nnI.pending;
      if(!pend) return;
      try{
        var ah=player.actionHistory||[];
        var found=null;
        // 从注入时的索引起，找第一个新增的 useCard（时间戳对齐，避免错配）
        for(var i=Math.max(0,pend.idx-1);i<ah.length&&!found;i++){
          var b=ah[i];
          if(b&&b.useCard){for(var j=0;j<b.useCard.length;j++){
            var e=b.useCard[j];var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null);
            if(cc){found=tagNoSuit(cc,player);break;}
          }}
        }
        var rec={inject:pend.tag, used:found, match: !!(found&&found===pend.tag), kind:pend.kind, fromIdx:pend.idx, toIdx:ah.length};
        if(pend.kind==='use') window.__nnI.pairs.push(rec);
        else window.__nnI.pairsResp.push(rec);   // 响应/取消类单列，不混进出牌配对
      }catch(e){}
      window.__nnI.pending=null;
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
            checkPending(player);
            var hs=player.getCards('h'), cands=[];
            for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i]);}catch(e){}}
            if(cands.length>=1){
              var W=window.__nnW||[],T=window.__nnT||1,phis=[],sc=[],mx=-1e9;
              for(var j=0;j<cands.length;j++){var ph=phi(cands[j],player);phis.push(ph);
                var v=0;for(var d=0;d<ph.length;d++)v+=(W[d]||0)*ph[d];sc.push(v);if(v>mx)mx=v;}
              var ex=[],sum=0;for(var j2=0;j2<sc.length;j2++){var e2=Math.exp((sc[j2]-mx)/T);ex.push(e2);sum+=e2;}
              var probs=ex.map(function(e){return e/sum});
              var pick=0;
              if(window.__nnE){var u=rnd(),acc=0;for(var j3=0;j3<probs.length;j3++){acc+=probs[j3];if(u<=acc){pick=j3;break;}}}
              else{var bi=0;for(var j4=1;j4<sc.length;j4++){if(sc[j4]>sc[bi])bi=j4;}pick=bi;}
              var meanPhi=[];for(var d2=0;d2<7;d2++){var m=0;for(var j5=0;j5<phis.length;j5++)m+=probs[j5]*phis[j5][d2];meanPhi.push(m);}
              var ent=0;for(var j6=0;j6<probs.length;j6++){if(probs[j6]>1e-12)ent-=probs[j6]*Math.log(probs[j6]);}
              window.__nnI.log.push({pick:phis[pick],mean:meanPhi,lp:Math.log(probs[pick]+1e-12),ent:ent,n:cands.length});
              window.__nnI.picks.push(tagOf(cands[pick],player));
              window.__nnI.pending={tag:tagNoSuit(cands[pick],player), idx:(player.actionHistory?player.actionHistory.length:0), kind:kind};
              if(kind==='use'){ev.ai1=(function(w2){return function(c){return c===w2?100:-1}})(cands[pick]);
                ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;window.__nnI.injUse++;}
              else if(kind==='resp'){ev.ai1=(function(w2){return function(c){return c===w2?100:-1}})(cands[pick]);
                ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;window.__nnI.injResp++;}
            } else if(kind==='resp'){
              ev.ai1=function(){return -1};ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;window.__nnI.injResp++;
            }
          }
          if(player===game.me&&ev&&ev.select&&ev.select.cards){window.__nnI.disc++;}
        }catch(e){}
        return ev;
      };
      w._nnIw=true; proto[name]=w;
    }
    wrapEvent('chooseToUse','use');
    wrapEvent('chooseToRespond','resp');
    wrapEvent('chooseToDiscard','disc');
    // 实例方法修正（身份模式必需）
    var fixed=0;
    for(var pi=0;pi<game.players.length;pi++){
      var pl=game.players[pi]; if(!pl) continue;
      var names=['chooseToUse','chooseToRespond','chooseToDiscard'];
      for(var wi=0;wi<names.length;wi++){
        var kk=names[wi];
        if(Object.prototype.hasOwnProperty.call(pl,kk)&&typeof pl[kk]==='function'&&!pl[kk]._nnIw){
          pl[kk]=proto[kk]; fixed++;
        }
      }
    }
    window.__nnI.instFix=fixed;
    return 'hooked fix='+fixed;
  }catch(e){return 'EXC '+e.message}})()`;
}
const ISTAT_FN = `(function(){try{var q=window.__nnI;if(!q)return 'null';
  return JSON.stringify({use:q.use,resp:q.resp,disc:q.disc,injUse:q.injUse,injResp:q.injResp,
    picks:q.picks.slice(0,80), log:q.log.slice(0,80), pairs:q.pairs.slice(0,80), pairsResp:q.pairsResp.slice(0,80), instFix:q.instFix, overArg:q.overArg})}catch(e){return 'ERR'}})()`;

let st = { w: [0,0,0,0,0,0,0], baseline: 0, games: [], instance: INSTANCE };
if (MODE === 'eval') {
  if (ARM === 'trained') {
    const j = JSON.parse(fs.readFileSync('p114_shared_w.json', 'utf8'));
    st.w = j.w; rec('[eval] 载入训练后 w=' + JSON.stringify(j.w) + ' games=' + j.games);
  } else {
    rec('[eval] 使用 w=0 对照');
  }
}
try { if (fs.existsSync(COLLECT)) { const j = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); st.w = j.w || st.w; st.baseline = j.baseline || 0; st.games = j.games || []; } } catch(e){}
const save = () => { try { fs.writeFileSync(COLLECT, JSON.stringify(st)); } catch(e){} };
function pushLocal() { try { fs.writeFileSync(`p114_w_i${INSTANCE}.json`, JSON.stringify({ w: st.w, games: st.games.length, baseline: st.baseline, at: Date.now() })); } catch(e){} }
function readShared() { try { if (!fs.existsSync(SHARED)) return null; const j = JSON.parse(fs.readFileSync(SHARED, 'utf8')); return Array.isArray(j.w) ? j : null; } catch(e) { return null; } }

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: `p114.gym.i${INSTANCE}.log`, autoAssertHidden: false, mode: GAME_MODE });
try {
  let warmed = false;
  for (let w = 0; w < 5 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=tw${INSTANCE}${w}&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('warm timeout')), 220000))]);
      warmed = true; rec('[warm] 成功');
    } catch (e) { rec(`[warm] 失败 ${String(e.message).slice(0,40)}`); await sleep(8000); }
  }
  for (let i = st.games.length; i < N; i++) {
    if (MODE === 'train' && i > 0 && i % SYNC_EVERY === 0) {
      const sh = readShared();
      if (sh) { st.w = sh.w; rec(`[sync] 采用共享 w=[${st.w.map(x=>x.toFixed(3)).join(',')}]`); }
      pushLocal();
    }
    const seed = `${ARM.slice(0,1)}${INSTANCE}${SEED_BASE + i}`;
    const row = { seed, i, started: false, done: false, reason: null };
    try {
      await evlPage(SET_SEED_FN(seed));
      const obs = await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${INSTANCE}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('reset timeout 220s')), 220000))
      ]);
      row.started = true; row.me = obs.name;
    } catch (e) { row.reason = String(e.message).slice(0, 50); st.games.push(row); save(); rec(`${seed} 起局失败`); continue; }
    await evlPage(makeHook(st.w, TEMP, MODE === 'train'));
    await evlPage(AUTO_FN);
    let over = false, lastUc = 0, lastHand = -1, lastChange = 0;
    const t0 = Date.now();
    for (let k = 0; k < 300; k++) {
      if (Date.now() - t0 > 200000) { row.reason = 'wallclock'; break; }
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
      row.causalSet = { picks: picks.length, hits: picks.filter(p => usedN.indexOf(norm(p)) >= 0).length };
      const pr = (row.istat.pairs || []);
      row.causalPair = { n: pr.length, match: pr.filter(x => x.match).length };
      // 胜负：身份模式以 me 存活 + 阵营判定
      const me = row.proof.me || {};
      row.identity = me.identity;
      const oa = row.istat ? row.istat.overArg : null;
      row.overArg = oa;
      row.victory = (oa === 'win') ? true : ((oa === 'lose') ? false : null);
      row.reward = (row.victory === true) ? 1 : (row.victory === false ? -1 : 0);
    }
    if (MODE === 'train' && row.done && row.istat && row.istat.log && row.istat.log.length) {
      const adv = (row.reward || 0) - st.baseline;
      let lsum = 0, lcnt = 0;
      for (const s2 of row.istat.log) {
        if (!s2 || !s2.pick || !s2.mean) continue;
        for (let d = 0; d < 7; d++) st.w[d] += LR * adv * ((s2.pick[d] || 0) - (s2.mean[d] || 0));
        lsum += -s2.lp; lcnt++;
      }
      row.loss = lcnt ? lsum / lcnt : null;
      st.baseline = st.baseline + ((row.reward || 0) - st.baseline) / (i + 1);
    }
    st.games.push(row); save();
    rec(`${seed} start=${row.started} done=${row.done} id=${row.identity} vic=${row.victory} ` +
        `inj(u=${row.istat?row.istat.injUse:'-'}/r=${row.istat?row.istat.injResp:'-'}) ` +
        `因果集=${row.causalSet?row.causalSet.hits+'/'+row.causalSet.picks:'-'} ` +
        `因果对=${row.causalPair?row.causalPair.match+'/'+row.causalPair.n:'-'} ` +
        `loss=${row.loss==null?'-':row.loss.toFixed(4)} ${row.reason||''}`);
  }
  if (MODE === 'train') pushLocal();
  const dn = st.games.filter(g => g.done);
  const won = dn.filter(g => g.victory === true).length;
  const cp = st.games.map(g => g.causalSet).filter(Boolean);
  const pp = cp.reduce((a,c)=>a+c.picks,0), hh = cp.reduce((a,c)=>a+c.hits,0);
  const apr = st.games.map(g => g.causalPair).filter(Boolean);
  const apn = apr.reduce((a,c)=>a+c.n,0), apm = apr.reduce((a,c)=>a+c.match,0);
  const started = st.games.filter(g => g.started).length;
  const losses = st.games.map(g => g.loss).filter(x => x != null);
  rec('');
  rec('===== 汇总 =====');
  rec(`起局=${started}/${st.games.length} done=${dn.length} 胜=${won} 胜率=${(won/Math.max(1,dn.length)).toFixed(3)}`);
  rec(`因果[集合交集]=${hh}/${pp}=${(hh/Math.max(1,pp)).toFixed(3)}  因果[逐次配对]=${apm}/${apn}=${(apm/Math.max(1,apn)).toFixed(3)}`);
  rec(`w=[${st.w.map(x=>x.toFixed(3)).join(',')}] baseline=${st.baseline.toFixed(3)}`);
  if (losses.length >= 4) { const k = Math.max(2, Math.floor(losses.length/3));
    rec(`loss 前1/3=${(losses.slice(0,k).reduce((a,b)=>a+b,0)/k).toFixed(4)} 后1/3=${(losses.slice(-k).reduce((a,b)=>a+b,0)/k).toFixed(4)} n=${losses.length}`); }
  st.summary = { started, att: st.games.length, done: dn.length, won,
    causalSet: [hh, pp], causalPair: [apm, apn], w: st.w, baseline: st.baseline };
  save();
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }