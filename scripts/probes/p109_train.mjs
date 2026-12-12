// p109_train.mjs —— P108 件3 真引擎训练档（有界）
// 规模：训练 40 局 + 评估两臂各 60 局（实测 71s/局）
// 策略：Q1 创建时 hook（写 ai1/ai2/result='ai'）+ 轻量线性 φ 打分（7 维，不上 LSTM）
// 对手：引擎内置规则 AI（对抗规则对手）
// 对照：w=0 同初始化对照臂，同批 seed，胜负两侧分开记
// 门禁：因果命中 >=0.8、起局成功率 >=80%
// 判据：训练臂 vs w=0 同批配对——方向一致性 + 配对四格 + CI（小样本，不设绝对门槛）
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const TRAIN_N = parseInt(process.env.TRAIN_N || '40', 10);
const EVAL_N = parseInt(process.env.EVAL_N || '60', 10);
const LR = parseFloat(process.env.LR || '0.05');
const TEMP = parseFloat(process.env.TEMP || '1.0');
const SEED_BASE = parseInt(process.env.SEED_BASE || '200', 10);
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const LOG = `p109_train.${RUN}.log`;
const COLLECT = 'p109_train.json';
const rec = l => { try { fs.appendFileSync(LOG, l + '\n'); } catch(e){} console.log(l); };

async function evlPage(expression) {
  let list;
  try {
    const ac = new AbortController(); const t = setTimeout(() => ac.abort(), 6000);
    const resp = await fetch('http://127.0.0.1:' + CDP_PORT + '/json', { signal: ac.signal });
    clearTimeout(t); list = await resp.json();
  } catch (e) { return 'EVL-TIMEOUT'; }
  const page = list.find(tm => tm.type === 'page' && tm.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  try { await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); }); } catch (e) { return 'EVL-TIMEOUT'; }
  await sleep(450);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await Promise.race([send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 5000))]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 160);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'ok'}catch(e){return 'ERR'}})()`;
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zA=g.zhu.isAlive();v=(g.me===g.zhu)?zA:!zA;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:over,victory:v})}catch(e){return 'ERR'}})()`;
// 终局四证 + victory + 用牌桶（真牌名）
const PROOF_FN = `(function(){try{
  var g=window.game, st=typeof _status!=='undefined'?_status:null;
  var over=st?!!st.over:false;
  var victory=null;
  if(over&&g&&g.zhu&&g.me){ try{ var zA=g.zhu.isAlive(); victory=(g.me===g.zhu)?zA:!zA; }catch(e){} }
  var alive=(g&&g.players)?g.players.filter(function(x){return x.alive;}).length:-1;
  var hp=(g&&g.players)?g.players.map(function(x){return x.name+':'+x.hp+'/'+x.maxHp;}):[];
  var used=[];
  if(g&&g.me&&g.me.actionHistory){ for(var i=0;i<g.me.actionHistory.length;i++){ var b=g.me.actionHistory[i]; if(b&&b.useCard) for(var j=0;j<b.useCard.length;j++){ var e=b.useCard[j]; var cc=e&&e.card?e.card:(e&&e.cards?e.cards[0]:null); used.push(cc?(String(cc.name)+(cc.number!=null?cc.number:'')):'?'); } } }
  var ident=(g&&g.me)?g.me.identity:null;
  return JSON.stringify({stOver:over, victory:victory, identity:ident, deadAll: alive===0, alive: alive,
    round: g&&g.roundNumber!=null?g.roundNumber:null, hp: hp, used: used.slice(0,60),
    players: g&&g.players?g.players.length:-1, me: g&&g.me?(g.me.name1||g.me.name):null})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;

// Q1 hook + 线性 φ（7 维）：score=w·φ，softmax 采样（训练）/ argmax（评估）
function makeQ1Hook(wArr, temp, explore) {
  return `(function(){try{
    if(window.__nnQ1) { window.__nnW=${JSON.stringify(wArr)}; window.__nnTemp=${temp}; window.__nnExpl=${explore}; return 'updated'; }
    window.__nnQ1={calls:0,injs:0,picks:[],log:[]};
    window.__nnW=${JSON.stringify(wArr)}; window.__nnTemp=${temp}; window.__nnExpl=${explore};
    var proto=lib.element.player;
    var ATK=['nanman','wanjian','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo','zhuman','qice','jieying'];
    var DEF=['shan','tao','wuxie'];
    var EQ=['zhangba','qilin','guanshi','fangtian','qinglong','qinggang','chitu','dilu','zhuahuang','hanbing','cixiong','guding','renwang','tengjia','baiyin','jueying','muniu','zhuge','bagua'];
    function nm(c,p){try{return String(lib.get.name(c,p))}catch(e){return ''}}
    function num(c,p){try{var n=lib.get.number(c,p);return (n==null)?5:n}catch(e){return 5}}
    function tagOf(c,p){try{var N=lib.get.name(c,p),n=lib.get.number(c,p),su=lib.get.suit(c,p);var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':'n';return String(N)+(n==null?'x':n)+s}catch(e){return '?'}}
    function phi(c,p){
      var N=nm(c,p);
      var isSha=N==='sha'?1:0, isAtk=ATK.indexOf(N)>=0?1:0, isDef=DEF.indexOf(N)>=0?1:0, isEq=EQ.indexOf(N)>=0?1:0;
      var isOther=(!isSha&&!isAtk&&!isDef&&!isEq)?1:0;
      return [1,isSha,isAtk,isDef,isEq,isOther,num(c,p)/13];
    }
    var s=987654321;
    function rnd(){ s=(s*1664525+1013904223)>>>0; return s/4294967296; }
    var wrap=function(orig){return function(){
      var player=this, args=Array.prototype.slice.call(arguments);
      var ev=orig.apply(this,args);
      window.__nnQ1.calls++;
      if(player===game.me&&ev&&ev.filterCard){
        try{
          var hs=player.getCards('h'), cands=[];
          for(var i=0;i<hs.length;i++){try{if(ev.filterCard(hs[i],player))cands.push(hs[i])}catch(e){}}
          if(cands.length>=1){
            var W=window.__nnW||[], T=window.__nnTemp||1;
            var phis=[], sc=[], mx=-1e9;
            for(var j=0;j<cands.length;j++){var ph=phi(cands[j],player);phis.push(ph);var v=0;for(var d=0;d<ph.length;d++)v+=(W[d]||0)*ph[d];sc.push(v);if(v>mx)mx=v;}
            var ex=[],sum=0;
            for(var j2=0;j2<sc.length;j2++){var e=Math.exp((sc[j2]-mx)/T);ex.push(e);sum+=e;}
            var probs=ex.map(function(e){return e/sum});
            var pick=0;
            if(window.__nnExpl){var u=rnd(),acc=0;for(var j3=0;j3<probs.length;j3++){acc+=probs[j3];if(u<=acc){pick=j3;break;}}}
            else{var bi=0;for(var j4=1;j4<sc.length;j4++){if(sc[j4]>sc[bi])bi=j4;}pick=bi;}
            var meanPhi=[];for(var d2=0;d2<7;d2++){var m=0;for(var j5=0;j5<phis.length;j5++)m+=probs[j5]*phis[j5][d2];meanPhi.push(m);}
            var ent=0;for(var j6=0;j6<probs.length;j6++){if(probs[j6]>1e-12)ent-=probs[j6]*Math.log(probs[j6]);}
            window.__nnQ1.log.push({pick:phis[pick],mean:meanPhi,lp:Math.log(probs[pick]+1e-12),ent:ent,n:cands.length});
            window.__nnQ1.picks.push(tagOf(cands[pick],player));
            ev.ai1=(function(w){return function(c){return c===w?100:-1}})(cands[pick]);
            ev.ai2=function(){return 1};
            ev.result='ai';
            _status.auto=true;
            window.__nnQ1.injs++;
          } else if(ev.forceOff===true){
            ev.ai1=function(){return -1};ev.ai2=function(){return 1};ev.result='ai';_status.auto=true;
          }
        }catch(e){}
      }
      return ev;
    };};
    proto.chooseToUse=wrap(proto.chooseToUse);
    for(var pi=0;pi<game.players.length;pi++){var pl=game.players[pi];if(pl&&typeof pl.chooseToUse==='function'&&!pl._nnQ1w){pl.chooseToUse=wrap(pl.chooseToUse);pl._nnQ1w=true;}}
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const Q1_LOG_FN = `(function(){try{var q=window.__nnQ1;if(!q)return 'null';return JSON.stringify({calls:q.calls,injs:q.injs,picks:q.picks.slice(0,60),log:q.log.slice(0,200)})}catch(e){return 'ERR'}})()`;

let state = { w: [0, 0, 0, 0, 0, 0, 0], baseline: 0, games: [], evalA: [], evalB: [], trainRate: null };
try { if (fs.existsSync(COLLECT)) { state = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); rec(`[resume] 训练局=${state.games.length} 评估A=${state.evalA.length} 评估B=${state.evalB.length}`); } } catch(e){}
const save = () => { try { fs.writeFileSync(COLLECT, JSON.stringify(state)); } catch(e){} };

async function playOne(gym, seed, wArr, temp, explore, enableHook) {
  const row = { seed, started: false, reason: null, done: false, proof: null, q1: null, causal: null };
  try {
    await evlPage(SET_SEED_FN(seed));
    const obs = await Promise.race([
      gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}` }),
      new Promise((r, j) => setTimeout(() => j(new Error('reset timeout 200s')), 200000))
    ]);
    row.started = true; row.me = obs.name;
  } catch (e) { row.reason = String(e.message).slice(0, 50); return row; }

  if (enableHook) await evlPage(makeQ1Hook(wArr, temp, explore));
  await evlPage(AUTO_FN);
  let over = false, lastUc = 0, lastHand = -1, lastChange = 0;
  const t0 = Date.now();
  for (let k = 0; k < 140; k++) {
    if (Date.now() - t0 > 110000) { row.reason = 'wallclock110s'; break; }
    await sleep(600);
    await evlPage(AUTO_FN);
    const s = await evlPage(SNAP_FN);
    if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') { row.reason = 'page-hang'; break; }
    let o = {}; try { o = JSON.parse(s); } catch(e){}
    if (o.over) { over = true; break; }
    const prog = (o.uc || 0) !== lastUc || o.hand !== lastHand;
    if (prog) { lastChange = k; lastUc = o.uc || 0; lastHand = o.hand; }
    if (k - lastChange >= 40 && k > 5) { row.reason = 'freeze40s'; break; }
  }
  row.done = over;
  try { row.proof = JSON.parse(await evlPage(PROOF_FN)); } catch(e) { row.proof = null; }
  try { const q = await evlPage(Q1_LOG_FN); row.q1 = (q && q !== 'null') ? JSON.parse(q) : null; } catch(e) {}
  if (row.proof && row.q1) {
    const norm = t => String(t).replace(/[shcdn]$/, '');
    const usedN = (row.proof.used || []).map(norm);
    const picks = row.q1.picks || [];
    const hit = picks.filter(p => usedN.indexOf(norm(p)) >= 0).length;
    row.causal = { picks: picks.length, hits: hit };
    row.victory = row.proof.victory;
    row.identity = row.proof.identity;
    row.reward = (row.victory === true) ? 1 : (row.victory === false ? -1 : 0);
  }
  return row;
}

function wilson(w, n, z = 1.96) {
  if (!n) return [0, 0, 0];
  const p = w / n, den = 1 + z*z/n;
  const c = (p + z*z/(2*n))/den, h = z*Math.sqrt((p*(1-p)+z*z/(4*n))/n)/den;
  return [p, Math.max(0, c-h), Math.min(1, c+h)];
}

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p109_train.gym.log', autoAssertHidden: false });
try {
  // 预热
  let warmed = false;
  for (let w = 0; w < 4 && !warmed; w++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=w${w}9&v=${Date.now()}` }),
        new Promise((r, j) => setTimeout(() => j(new Error('warm timeout')), 200000))]);
      warmed = true; rec('[warm] 成功');
    } catch (e) { rec(`[warm] 失败 ${String(e.message).slice(0,40)}`); await sleep(8000); }
  }

  // ---- 训练 40 局（Q1 hook + 线性 φ + REINFORCE）----
  for (let i = state.games.length; i < TRAIN_N; i++) {
    const seed = 't' + (SEED_BASE + i);
    const row = await playOne(gym, seed, state.w, TEMP, true, true);
    rec(`[train ${i+1}/${TRAIN_N}] ${seed} start=${row.started} done=${row.done} ` +
        `victory=${row.victory} R=${row.reward} inj=${row.q1 ? row.q1.injs : 0} ` +
        `causal=${row.causal ? row.causal.hits + '/' + row.causal.picks : '-'} ${row.reason || ''}`);
    if (row.done && row.q1 && row.q1.log && row.q1.log.length) {
      const adv = (row.reward || 0) - state.baseline;
      for (const st of row.q1.log) {
        if (!st || !st.pick || !st.mean) continue;
        for (let d = 0; d < 7; d++) state.w[d] += LR * adv * ((st.pick[d] || 0) - (st.mean[d] || 0));
      }
      state.baseline = state.baseline + ((row.reward || 0) - state.baseline) / (i + 1);
    }
    state.games.push(row); save();
  }
  rec(`[train] 完成 ${state.games.length} 局 w=[${state.w.map(x => x.toFixed(3)).join(',')}] baseline=${state.baseline.toFixed(3)}`);

  // ---- 评估两臂各 60 局（同批 seed）：训练后 w vs w=0 ----
  const evalSeeds = [];
  for (let i = 0; i < EVAL_N; i++) evalSeeds.push('e' + (SEED_BASE + 1000 + i));
  for (let i = state.evalA.length; i < EVAL_N; i++) {
    const row = await playOne(gym, evalSeeds[i], state.w, 1.0, false, true);
    rec(`[evalA ${i+1}/${EVAL_N}] ${evalSeeds[i]} done=${row.done} victory=${row.victory} R=${row.reward} ` +
        `inj=${row.q1 ? row.q1.injs : 0} causal=${row.causal ? row.causal.hits + '/' + row.causal.picks : '-'}`);
    state.evalA.push(row); save();
  }
  for (let i = state.evalB.length; i < EVAL_N; i++) {
    const row = await playOne(gym, evalSeeds[i], [0,0,0,0,0,0,0], 1.0, false, true);
    rec(`[evalB ${i+1}/${EVAL_N}] ${evalSeeds[i]} done=${row.done} victory=${row.victory} R=${row.reward} ` +
        `inj=${row.q1 ? row.q1.injs : 0} causal=${row.causal ? row.causal.hits + '/' + row.causal.picks : '-'}`);
    state.evalB.push(row); save();
  }

  // ---- 汇总 ----
  const sum = (arr) => {
    const done = arr.filter(r => r.done && r.victory != null);
    const won = done.filter(r => r.victory === true).length;
    const att = arr.length, started = arr.filter(r => r.started).length;
    const cp = arr.map(r => r.causal).filter(Boolean);
    const picks = cp.reduce((a,c)=>a+c.picks,0), hits = cp.reduce((a,c)=>a+c.hits,0);
    const [p, lo, hi] = wilson(won, done.length);
    const zhu = done.filter(r => r.identity === 'zhu'), fan = done.filter(r => r.identity === 'fan');
    return { attempts: att, started, startRate: att ? started/att : 0, done: done.length,
      won, winRate: p, ci: [lo, hi],
      zhu: { n: zhu.length, won: zhu.filter(r=>r.victory===true).length },
      fan: { n: fan.length, won: fan.filter(r=>r.victory===true).length },
      causal: { picks, hits, rate: picks ? hits/picks : null } };
  };
  const SA = sum(state.evalA), SB = sum(state.evalB);
  // 配对四格
  let onlyA = 0, onlyB = 0, both = 0, none = 0;
  for (let i = 0; i < Math.min(state.evalA.length, state.evalB.length); i++) {
    const a = state.evalA[i], b = state.evalB[i];
    if (!a.done || !b.done || a.victory == null || b.victory == null) continue;
    if (a.victory && b.victory) both++;
    else if (a.victory) onlyA++;
    else if (b.victory) onlyB++;
    else none++;
  }
  rec('');
  rec('===== P109 训练档汇总 =====');
  rec(`训练局=${state.games.length} w=[${state.w.map(x=>x.toFixed(3)).join(',')}] baseline=${state.baseline.toFixed(3)}`);
  rec(`臂A(训练后w)  起局=${SA.started}/${SA.attempts}(${(SA.startRate*100).toFixed(0)}%) done=${SA.done} 胜=${SA.won} 胜率=${SA.winRate.toFixed(3)} CI=${SA.ci[0].toFixed(3)}..${SA.ci[1].toFixed(3)}`);
  rec(`    zhu ${SA.zhu.won}/${SA.zhu.n}  fan ${SA.fan.won}/${SA.fan.n}  因果=${SA.causal.hits}/${SA.causal.picks}=${SA.causal.rate==null?'-':SA.causal.rate.toFixed(3)}`);
  rec(`臂B(w=0)      起局=${SB.started}/${SB.attempts}(${(SB.startRate*100).toFixed(0)}%) done=${SB.done} 胜=${SB.won} 胜率=${SB.winRate.toFixed(3)} CI=${SB.ci[0].toFixed(3)}..${SB.ci[1].toFixed(3)}`);
  rec(`    zhu ${SB.zhu.won}/${SB.zhu.n}  fan ${SB.fan.won}/${SB.fan.n}  因果=${SB.causal.hits}/${SB.causal.picks}=${SB.causal.rate==null?'-':SB.causal.rate.toFixed(3)}`);
  rec(`配对四格: 仅A胜=${onlyA} 仅B胜=${onlyB} 皆胜=${both} 皆负=${none}  差=${(SA.winRate-SB.winRate).toFixed(3)*100}pt`);
  state.summary = { A: SA, B: SB, paired: { onlyA, onlyB, both, none }, w: state.w, baseline: state.baseline, config: { TRAIN_N, EVAL_N, LR, TEMP, SEED_BASE } };
  save();
  rec('saved p109_train.json');
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }