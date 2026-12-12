// p101_train_probe.mjs —— Q2 正题：参数化策略 + 短程训练信号探针
// 接线：Q1 已证 chooseToUse 创建时 hook（写 ai1/ai2/result='ai'，牌级因果 0.89）
//       + bot.js 全座位/完整局采集（p90_gym reset 驱动整局到 over）
// 策略：softmax over 候选牌，分数 = w·φ(card)（7 维牌级特征，线性参数化）
// 训练：REINFORCE（episodic reward = 胜+1/负-1，running-mean baseline）
// 判据（降级为「训练信号存在」）：loss 可降 + reward 随训练步方向一致（先证梯度可学，不冲打赢基线）
// 不依赖同起局配对：训练用大量对局，配对只在最终评估；地基问题绕过而非硬修。
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_PORT = parseInt(process.env.CDP_PORT || '9222', 10);
const N_GAMES = parseInt(process.env.N_GAMES || '24', 10);
const LR = parseFloat(process.env.LR || '0.05');
const TEMP = parseFloat(process.env.TEMP || '1.0');
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p101_train.${RUN}.step.log`;
const W_ZERO = process.env.W_ZERO === '1';
const COLLECT = W_ZERO ? 'p101_train_zero.json' : 'p101_train_probe.json';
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
  await sleep(450);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const r2 = await Promise.race([
    send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 6000))
  ]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 200);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zAlive=g.zhu.isAlive(); v=(g.me===g.zhu)?zAlive:!zAlive;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:over,victory:v})}catch(e){return 'ERR '+e.message}})()`;
const AUTO_ONLY_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'seed:'+localStorage.getItem('__nn_seed_override')}catch(e){return 'ERR '+e.message}})()`;
// 训练 hook：softmax 采样，w 与 RNG 种子由 Node 注入；决策日志供 REINFORCE
function makeTrainHook(wArr, rngSeed) {
  return `(function(){try{
    var proto = lib.element.player;
    window.__nnPol = { calls:0, injects:0, cancels:0, log:[] };
    window.__nnTrainW = ${JSON.stringify(wArr)};
    window.__nnTemp = ${TEMP};
    window.__nnPolHook = true;
    var s = (${rngSeed}>>>0) || 1;
    function rnd(){ s = (s*1664525+1013904223)>>>0; return s/4294967296; }
    var ATK=['nanman','wanzhuang','juedou','guohe','shunshou','huogong','jiedao','bingliang','lebu','tiesuo','zhuman','qice','jieying'];
    var DEF=['shan','tao','wuxie'];
    var EQ=['zhangba','qilin','guanshi','fangtian','qinglong','qinggang','chitu','dilu','zhuahuang','hanbing','cixiong','guding','renwang','tengjia','baiyin','jueying','muniu','zhuge','bagua'];
    function nm(c,p){ try{ return String(lib.get.name(c,p)); }catch(e){ return ''; } }
    function num(c,p){ try{ var n=lib.get.number(c,p); return (n===null||n===undefined)?5:n; }catch(e){ return 5; } }
    function phi(c,p){
      var N=nm(c,p);
      var isSha=N==='sha'?1:0, isAtk=ATK.indexOf(N)>=0?1:0, isDef=DEF.indexOf(N)>=0?1:0, isEq=EQ.indexOf(N)>=0?1:0;
      var isOther=(!isSha&&!isAtk&&!isDef&&!isEq)?1:0;
      return [1, isSha, isAtk, isDef, isEq, isOther, num(c,p)/13];
    }
    var makeWrap=function(orig){ return function(){
      var player=this, args=Array.prototype.slice.call(arguments);
      var ev=orig.apply(this,args);
      window.__nnPol.calls++;
      if (player===game.me && ev && ev.filterCard) {
        try {
          var hs=player.getCards('h'), cands=[];
          for (var i=0;i<hs.length;i++){ try{ if(ev.filterCard(hs[i],player)) cands.push(hs[i]); }catch(e){} }
          if (cands.length>=1){
            var W=window.__nnTrainW||[], T=window.__nnTemp||1.0;
            var sc=[], mx=-1e9, phs=[];
            for (var j=0;j<cands.length;j++){ var ph=phi(cands[j],player); phs.push(ph); var v=0; for(var d=0;d<ph.length;d++) v+=(W[d]||0)*ph[d]; sc.push(v); if(v>mx) mx=v; }
            var ex=[], sum=0;
            for (var j2=0;j2<sc.length;j2++){ var e=Math.exp((sc[j2]-mx)/T); ex.push(e); sum+=e; }
            var u=rnd()*sum, acc=0, pi=0;
            for (var j3=0;j3<ex.length;j3++){ acc+=ex[j3]; if(u<=acc){ pi=j3; break; } }
            var probs=ex.map(function(e){return e/sum;});
            var ent=0; for (var j4=0;j4<probs.length;j4++){ if(probs[j4]>1e-12) ent-=probs[j4]*Math.log(probs[j4]); }
            var meanPhi=new Array(phs[0].length); for(var d3=0;d3<meanPhi.length;d3++) meanPhi[d3]=0;
            for (var j5=0;j5<phs.length;j5++){ for(var d4=0;d4<meanPhi.length;d4++) meanPhi[d4]+=probs[j5]*phs[j5][d4]; }
            window.__nnPol.log.push({pick:phs[pi], mean:meanPhi, ent:ent, lp:Math.log(probs[pi]+1e-12), n:cands.length});
            ev.ai1=(function(w){ return function(c){ return c===w?100:-1; }; })(cands[pi]);
            ev.ai2=function(){return 1;};
            ev.result='ai';
            _status.auto=true;
            window.__nnPol.injects++;
          } else if (ev.forceOff===true) {
            ev.ai1=function(){return -1;}; ev.ai2=function(){return 1;}; ev.result='ai'; _status.auto=true; window.__nnPol.cancels++;
          }
        } catch(e){}
      }
      return ev;
    }; };
    proto.chooseToUse=makeWrap(proto.chooseToUse);
    for (var pj=0;pj<game.players.length;pj++){ var pl=game.players[pj]; if(pl&&typeof pl.chooseToUse==='function'&&!pl._nnTwWrapped){ pl.chooseToUse=makeWrap(pl.chooseToUse); pl._nnTwWrapped=true; } }
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const LOG_FN = `(function(){try{var p=window.__nnPol;if(!p)return 'null';return JSON.stringify({calls:p.calls,injects:p.injects,cancels:p.cancels,log:p.log.slice(0,400)})}catch(e){return 'ERR '+e.message}})()`;

// ---- 参数与状态 ----
const D = 7;
let w = new Array(D).fill(0);
const games = [];            // 每局记录
let baseline = 0;            // running mean reward
let gamesSeen = 0;

try { if (fs.existsSync(COLLECT)) {
  const c = JSON.parse(fs.readFileSync(COLLECT, 'utf8'));
  if (c.w) w = c.w;
  if (Array.isArray(c.games)) games.push(...c.games);
  gamesSeen = games.length;
  if (c.baseline != null) baseline = c.baseline;
  rec(`[resume] 读回 ${gamesSeen} 局，w=${JSON.stringify(w.map(x=>+x.toFixed(3)))} baseline=${baseline.toFixed(3)}`);
} } catch(e){}
const save = () => { try { fs.writeFileSync(COLLECT, JSON.stringify({ w, baseline, games })); } catch(e){} };

const gym = await createGym({ cdpPort: CDP_PORT, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p101_train.log', autoAssertHidden: false });
// 引擎初始化后净化扩展列表：headless 下劫持扩展（更新保护等）调 getFileList 读 lib.node.fs
// 抛异常（实测每次 init 9 次），把对局推回主菜单。此处仅从 lib.config.extensions 剔除它们
// 并持久化——pack 加载不受影响（all.mode 已验证完整），不清缓存、不改服务器。
const PURGE_EXT_FN = `(function(){try{
  var B=['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换','太虚幻境'];
  if(!window.lib||!lib.config) return 'no-lib';
  if(!Array.isArray(lib.config.extensions)) return 'no-ext';
  var before=lib.config.extensions.length;
  lib.config.extensions=lib.config.extensions.filter(function(x){return B.indexOf(x)<0;});
  try{ if(window.game&&game.saveConfig) game.saveConfig('extensions',lib.config.extensions); }catch(e){}
  return JSON.stringify({before:before,after:lib.config.extensions.length,list:lib.config.extensions});
}catch(e){return 'ERR '+e.message}})()`;
try {
  // 预热一次到 init 完成，然后净化扩展，再走常规 reset（reload 后读干净列表）
  for (let pu = 0; pu < 4; pu++) {
    await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
    await sleep(22000);
    const pr = await evlPage(PURGE_EXT_FN);
    rec(`[train] 扩展净化#${pu}: ${pr}`);
    if (pr && pr.indexOf('"after":') >= 0) {
      const m = /"after":(\d+)/.exec(pr);
      if (m && parseInt(m[1], 10) <= 3) { rec('[train] 扩展列表已收敛'); break; }
    }
    await sleep(3000);
  }
  let warmed = false;
  for (let t = 0; t < 8 && !warmed; t++) {
    try {
      await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`);
      await sleep(12000);
      await Promise.race([
        gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=trainwarm${t}&v=${Date.now()}` }),
        new Promise((res, rej) => setTimeout(() => rej(new Error('warm timeout')), 260000))
      ]);
      warmed = true; rec('[train] 热身成功');
    } catch (e) {
      const d = await evlPage(`(function(){try{var c=(typeof lib!=='undefined')?lib.config:null;return JSON.stringify({url:location.href.slice(0,50),lib:typeof __nn_lib,game:typeof window.game,hasAll:!!(c&&c.all),allMode:c&&c.all?c.all.mode:null,mode:c?c.mode:null,ext:c&&c.extensions?c.extensions.length:-1,ds:localStorage.getItem('noname_0.9_directstart'),loop:localStorage.getItem('__nn_loop'),players:window.game&&game.players?game.players.length:-1})}catch(e2){return 'ERR '+e2.message}})()`);
      rec(`[train] 热身失败(${String(e.message).slice(0,40)}) dump=${d}`);
      await sleep(12000);
    }
  }
  for (let gi = gamesSeen; gi < N_GAMES; gi++) {
    const seed = 't' + gi;
    let obs = null, fail = 0;
    while (fail < 3) {
      try {
        await evlPage(SET_SEED_FN(seed));
        obs = await Promise.race([
          gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${gi}` }),
          new Promise((res, rej) => setTimeout(() => rej(new Error('reset timeout')), 260000))
        ]);
        break;
      } catch (e) {
        fail++; rec(`[${seed}] reset 失败(${String(e.message).slice(0,40)})`);
        try { await evlPage(`(function(){try{location.href='http://127.0.0.1:8089/index.html';}catch(e){}})()`); } catch(e2){}
        await sleep(8000);
      }
    }
    if (!obs) { rec(`[${seed}] 跳过`); continue; }
    rec(`[${seed}] me=${obs.name} mode=${W_ZERO?"W0":"TRAIN"} w=${JSON.stringify(w.map(x=>+x.toFixed(2)))}`);
    // 等 in-game
    let hand0 = -1;
    for (let i = 0; i < 30; i++) {
      const nmj = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
      let o = {}; try { o = JSON.parse(nmj); } catch(e){}
      if ((o.hand || 0) > 0 && o.me) { hand0 = o.hand; break; }
      await sleep(1300);
    }
    // 装训练 hook（w + 本局 RNG 种子）
    await evlPage(makeTrainHook(w, 1013904223 ^ (gi * 2654435761)));
    await evlPage(AUTO_ONLY_FN);
    let over = false, victory = null, ucFinal = 0;
    const tWall = Date.now();
    let lastUc = 0, lastHand = hand0, lastChange = 0;
    for (let k = 0; k < 160; k++) {
      if (Date.now() - tWall > 130000) { rec(`[${seed}] 墙钟130s 判弃`); break; }
      await sleep(500);
      await evlPage(AUTO_ONLY_FN);
      const s = await evlPage(SNAP_FN);
      if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') { rec(`[${seed}] 页面挂死 丢弃`); break; }
      let o = {}; try { o = JSON.parse(s); } catch(e){}
      if (o.over) { over = true; victory = o.victory; ucFinal = o.uc || 0; break; }
      const prog = (o.uc || 0) !== lastUc || o.hand !== lastHand;
      if (prog) { lastChange = k; lastUc = o.uc || 0; lastHand = o.hand; }
      if (k - lastChange >= 40 && k > 5) {
        // 完整 dump（照抄 p100i 格式 + hook/日志/事件链），定位具体断点
        const dump = await evlPage(`(function(){try{var g=window.game,st=typeof _status!=='undefined'?_status:null;var ch=[];var e=st?st.event:null,n=0;while(e&&n<8){ch.push(e.name||'?');e=e.parent;n++;}var p=window.__nnPol;return JSON.stringify({hook:window.__nnPolHook?'y':'n',calls:p?p.calls:null,injs:p?p.injects:null,cancels:p?p.cancels:null,logn:p&&p.log?p.log.length:null,players:g.players?g.players.length:-1,me:g.me?(g.me.name1||g.me.name):null,hand:g.me&&g.me.getCards?g.me.getCards('h').length:-1,over:st?!!st.over:false,paused:st?!!st.paused:false,paused2:st?!!st.paused2:false,auto:st?!!st.auto:false,imchoosing:st?!!st.imchoosing:null,ev:st&&st.event?st.event.name:'none',chain:ch,hasRes:st&&st.event?JSON.stringify(st.event.result).slice(0,40):null,uc:(function(){var c=0;if(g.me&&g.me.actionHistory){for(var i=0;i<g.me.actionHistory.length;i++){var b=g.me.actionHistory[i];if(b&&b.useCard)c+=b.useCard.length;}}return c})()})}catch(e){return 'ERR '+e.message}})()`);
        rec(`[${seed}] t=${k}s 冻结dump] ${dump}`);
        break;
      }
    }
    // 读决策日志
    let lg = null; try { const raw = await evlPage(LOG_FN); if (raw && raw !== 'null') lg = JSON.parse(raw); } catch(e){}
    if (!over) { rec(`[${seed}] 未完成（over=false），不参与更新`); continue; }
    const R = victory === true ? 1 : -1;
    const nInj = lg ? lg.injects : 0;
    // REINFORCE 更新（episodic，所有决策同 reward）
    const adv = W_ZERO ? 0 : (R - baseline);
    let meanEnt = 0, meanLp = 0, gnorm = 0, cnt = 0;
    if (lg && Array.isArray(lg.log)) {
      for (const step of lg.log) {
        if (!step || !step.pick || !step.mean) continue;
        cnt++;
        meanEnt += step.ent; meanLp += step.lp;
        for (let d = 0; d < D; d++) {
          const g = adv * ((step.pick[d] || 0) - (step.mean[d] || 0));
          w[d] += LR * g;
          gnorm += g * g;
        }
      }
      meanEnt = cnt ? meanEnt / cnt : 0;
      meanLp = cnt ? meanLp / cnt : 0;
      gnorm = cnt ? Math.sqrt(gnorm / (cnt * D)) : 0;
    }
    gamesSeen++;
    baseline = baseline + (R - baseline) / gamesSeen;
    games.push({ i: gi, seed, me: obs.name, victory, reward: R, uc: ucFinal, injects: nInj, decisions: cnt, ent: +meanEnt.toFixed(3), lp: +meanLp.toFixed(3), gnorm: +gnorm.toFixed(4), baseline: +baseline.toFixed(3), w: w.map(x=>+x.toFixed(3)) });
    save();
    rec(`[${seed}] DONE victory=${victory} R=${R} inj=${nInj} dec=${cnt} lp=${meanLp.toFixed(3)} ent=${meanEnt.toFixed(3)} gnorm=${gnorm.toFixed(4)} baseline=${baseline.toFixed(3)}`);
  }
  // ---- 探针汇总 ----
  const done = games.filter(g => g.victory !== null && g.victory !== undefined);
  const n = done.length;
  if (n >= 4) {
    const third = Math.max(2, Math.floor(n / 3));
    const first = done.slice(0, third), last = done.slice(-third);
    const mean = arr => arr.reduce((a,b)=>a+b,0)/arr.length;
    const rFirst = mean(first.map(g=>g.reward)), rLast = mean(last.map(g=>g.reward));
    const lpFirst = mean(first.map(g=>g.lp)), lpLast = mean(last.map(g=>g.lp));
    const entFirst = mean(first.map(g=>g.ent)), entLast = mean(last.map(g=>g.ent));
    const winRate = done.filter(g=>g.victory===true).length / n;
    // reward 与步序的方向一致性（Pearson）
    const xs = done.map((g,idx)=>idx), ys = done.map(g=>g.reward);
    const mx = mean(xs), my = mean(ys);
    let num=0, dx=0, dy=0;
    for (let i=0;i<n;i++){ num += (xs[i]-mx)*(ys[i]-my); dx += (xs[i]-mx)**2; dy += (ys[i]-my)**2; }
    const corr = (dx>0&&dy>0) ? num/Math.sqrt(dx*dy) : 0;
    rec('');
    rec('================ 训练信号探针汇总 ================');
    rec(`局数=${n} 胜=${done.filter(g=>g.victory===true).length} 胜率=${winRate.toFixed(3)} 平均注入/局=${(done.reduce((a,b)=>a+b.injects,0)/n).toFixed(1)} 平均决策数/局=${(done.reduce((a,b)=>a+b.decisions,0)/n).toFixed(1)}`);
    rec(`reward 均值：前1/3=${rFirst.toFixed(3)} 后1/3=${rLast.toFixed(3)} 差=${(rLast-rFirst).toFixed(3)}`);
    rec(`loss(=-logπ)：前1/3=${(-lpFirst).toFixed(3)} 后1/3=${(-lpLast).toFixed(3)} 差=${(-lpLast)-(-lpFirst) < 0 ? '' : ''}${(( -lpLast) - (-lpFirst)).toFixed(3)}`);
    rec(`策略熵：前1/3=${entFirst.toFixed(3)} 后1/3=${entLast.toFixed(3)}`);
    rec(`reward~步序 Pearson r=${corr.toFixed(3)}`);
    rec(`最终 w=[${w.map(x=>x.toFixed(3)).join(', ')}]`);
    rec('===============================================');
    fs.writeFileSync('p101_train_probe_summary.json', JSON.stringify({
      n, winRate, rFirst, rLast, corr, lpFirst, lpLast, entFirst, entLast, w, baseline
    }, null, 1));
  } else {
    rec(`[汇总] 有效局数不足（${n}），不产出探针结论`);
  }
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }