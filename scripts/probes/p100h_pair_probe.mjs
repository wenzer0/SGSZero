// p100h_pair_probe.mjs —— 配对采样可行性探测（P99 件2 Q2 第一步）
// 判据（修正版）：每 seed 一对配对。seed 池 s1/s2/s3...，
// 每 seed 跑一局 A 遍（全局注候选[0]）+ 一局 B 遍（全局注候选[last]），
// 同 seed 跨 reload 状态指纹 F 相同（固定种子复现已验证），自动配对 (F,a,b,reward_a,reward_b)。
// 判定：≥1 对 reward_a!=reward_b → 配对采样可行；全配对 tie → return 对单步动作不敏感（落盘上报）；
// 全部 seed 无 valid 配对（F 复现失败）→ 固定起局复现不可行（上报）。
// reward 由终局 me 阵营胜负推导：me==zhu ? zhu.isAlive() : !zhu.isAlive()。
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RUN = new Date().toISOString().replace(/\D/g, '').slice(0, 12);
const STEPLOG = `p100h_pair.${RUN}.step.log`;
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };
async function evlPage(expression) {
  let list;
  try {
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 6000);
    const resp = await fetch('http://127.0.0.1:9222/json', { signal: ac.signal });
    clearTimeout(t);
    list = await resp.json();
  } catch (e) { return 'EVL-TIMEOUT'; }
  const page = list.find(tm => tm.type === 'page' && tm.url.indexOf('127.0.0.1:8089') !== -1);
  if (!page) return 'NO-PAGE';
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0; const pending = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  try {
    await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  } catch (e) { return 'EVL-TIMEOUT'; }
  await sleep(600);
  const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  // 整体硬超时：页面主线程忙死时 evaluate 永不返回，挂死整批（s224 zhoucang 实测）
  const r2 = await Promise.race([
    send('Runtime.evaluate', { expression, returnByValue: true }),
    new Promise(res => setTimeout(() => res({ result: { result: { value: 'EVL-TIMEOUT' }, timeout: true } }), 5000))
  ]);
  ws.close();
  if (r2.result && r2.result.exceptionDetails) return 'EXC:' + String(r2.result.exceptionDetails.text).slice(0, 200);
  return r2.result && r2.result.result ? r2.result.result.value : 'EMPTY';
}
const SNAP_FN = `(function(){try{var g=window.game,p=g&&g.me,st=typeof _status!=='undefined'?_status:null;var n=0;if(p&&Array.isArray(p.actionHistory)){for(var i=0;i<p.actionHistory.length;i++){var b=p.actionHistory[i];if(b&&b.useCard&&b.useCard.length)n+=b.useCard.length;}}var over=st?!!st.over:false;var v=null;if(over&&g&&g.zhu&&g.me){try{var zAlive=g.zhu.isAlive(); v=(g.me===g.zhu)?zAlive:!zAlive;}catch(e){}}return JSON.stringify({uc:n,hand:p&&p.getCards?p.getCards('h').length:-1,round:g&&g.roundNumber!=null?g.roundNumber:null,over:over,victory:v})}catch(e){return 'ERR '+e.message}})()`;
// 页面 hook：A 遍注候选[0]，B 遍注候选[last]；记录 F（事件内采样）+ 候选张数 + 注入 tag + 注入时刻的全局随机种子
function makeHook(mode) {
  return `(function(){try{
    if(window.__nnPairHook) return 'already';
    var proto = lib.element.player;
    window.__nnPair = { calls:0, injected:0, F:null, candN:0, pickTag:null };
    var mode = ${JSON.stringify(mode)};
    var makeWrap = function(orig){
      return function(){
        var args = Array.prototype.slice.call(arguments);
        var player = this;
        var ev = orig.apply(this, args);
        window.__nnPair.calls++;
        if (player === game.me && ev && ev.filterCard && !window.__nnPair.F) {
          try {
            var hs = player.getCards('h');
            var cands = [];
            for (var i = 0; i < hs.length; i++) { try { if (ev.filterCard(hs[i], player)) cands.push(hs[i]); } catch(e){} }
            if (cands.length >= 2) {
              var pick = mode === 'A' ? cands[0] : cands[cands.length - 1];
              window.__nnPair.pickTag = (function(c){ var nm=lib.get.name(c,player); var num=lib.get.number(c,player); var su=lib.get.suit(c,player); var s=su==='spade'?'s':su==='heart'?'h':su==='club'?'c':su==='diamond'?'d':su==='none'?'n':''; return String(nm)+(num===null?'x':num)+s; })(pick);
              ev.ai1 = (function(w){ return function(c){ return c === w ? 100 : -1; }; })(pick);
              ev.ai2 = function(){ return 1; };
              ev.result = 'ai';
              _status.auto = true;
              window.__nnPair.injected++;
              window.__nnPair.candN = cands.length;
              (function(){ try { var g=game, st=typeof _status!=='undefined'?_status:null, p=player;
                function su(su){if(su==='spade')return 's';if(su==='heart')return 'h';if(su==='club')return 'c';if(su==='diamond')return 'd';if(su==='none')return 'n';return '';}
                function tag(c){ try{ var nm=lib.get.name(c,p); var num=lib.get.number(c,p); var s=su(lib.get.suit(c,p)); return String(nm)+(num===null?'x':num)+s; }catch(e){ return String(c&&c.nodeName||'?'); } }
                var hs2=p.getCards('h').map(function(c){return tag(c);}).sort();
                var others=g.players.filter(function(x){return x!==p;}).map(function(x){return (x.name1||x.name)+':'+(x.countCards?x.countCards('h'):-1);}).sort();
                var top=st&&st.event; var phases=[]; var e2=top; var n3=0; while(e2&&n3<8){ if(typeof e2.name==='string'&&e2.name.indexOf('phase')!==-1) phases.push(e2.name); e2=e2.parent; n3++; }
                var phase=phases.join('>')||'?';
                var role=(g.zhu&&p===g.zhu)?'zhu':'fan';
                window.__nnPair.F = JSON.stringify({role:role,round:g.roundNumber!=null?g.roundNumber:null,phase:phase,hand:hs2,others:others});
              } catch(e){ window.__nnPair.F='ERR '+e.message; } })();
            }
          } catch(e){}
        }
        return ev;
      };
    };
    proto.chooseToUse = makeWrap(proto.chooseToUse);
    var g = game;
    for (var pi = 0; pi < g.players.length; pi++) {
      var pl = g.players[pi];
      if (pl && typeof pl.chooseToUse === 'function' && !pl._nnPairWrapped) { pl.chooseToUse = makeWrap(pl.chooseToUse); pl._nnPairWrapped = true; }
    }
    return 'hooked';
  }catch(e){return 'EXC '+e.message}})()`;
}
const AUTO_ONLY_FN = `(function(){try{if(typeof _status!=='undefined')_status.auto=true;if(window.game&&game.resume)game.resume();if(window.game&&game.loop)game.loop();}catch(e){}return ''})()`;
const SET_SEED_FN = seed => `(function(){try{localStorage.setItem('__nn_seed_override','${seed}');return 'seed:'+localStorage.getItem('__nn_seed_override')}catch(e){return 'ERR '+e.message}})()`;

// 种子池：N_SEEDS 个种子，每 seed 每 mode 跑 REPEAT 局（抗种子漂移：同 seed 可能复现 or 漂移，
// 全局 F 池交叉配对 —— 覆盖用户首选「固定起局复现」+ 备选「st_hash 找同状态」两条路）
const N_SEEDS = parseInt(process.env.N_SEEDS || '8', 10);
const REPEAT = parseInt(process.env.REPEAT || '2', 10); // 每 seed 每 mode 局数
const SEED_BASE = parseInt(process.env.SEED_BASE || '0', 10); // seed 编号起点（s(SEED_BASE+1)）
const SEG = parseInt(process.env.SEG || '0', 10); // 段号：0=全部，1=前一半，2=后一半
const COLLECT = 'p100h_pair.json';
let records = [];
try { if (fs.existsSync(COLLECT)) { const c = JSON.parse(fs.readFileSync(COLLECT, 'utf8')); records = c.records || []; rec(`[resume] 读回 ${records.length} 局 (A=${records.filter(r=>r.mode==='A').length}, B=${records.filter(r=>r.mode==='B').length})`); } } catch(e){}
const saveCollect = () => { try { fs.writeFileSync(COLLECT, JSON.stringify({ records })); } catch(e){} };

// 计算本段种子范围
let seedStart = 0, seedEnd = N_SEEDS;
if (SEG === 1) { seedEnd = Math.floor(N_SEEDS / 2); }
else if (SEG === 2) { seedStart = Math.floor(N_SEEDS / 2); }

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100h_pair.log', autoAssertHidden: false });
try {
  rec(`[段${SEG}] 种子范围 seed ${seedStart}..${seedEnd}，每 seed 每mode ${REPEAT} 局`); // 收尾全局判定：
  const frozenCount = {}; // 每 seed 冻结累计，≥5 则跳过该 seed 剩余所有尝试（dongyun 型必冻 seed）
  const modes = (process.env.MODE_PREF === 'B') ? ['B', 'A'] : ['A', 'B'];
  for (let si = seedStart; si < seedEnd; si++) {
    const seed = 's' + (si + 1 + SEED_BASE);
    for (const mode of modes) {
      const haveN = records.filter(r => r.seed === seed && r.mode === mode).length;
      for (let rep = haveN; rep < REPEAT; rep++) {
        if ((frozenCount[seed] || 0) >= 3) { rec(`[${seed} ${mode}遍#${rep}] 跳过（冻结≥3，必冻 seed）`); break; }
        let done = false;
        for (let attempt = 0; attempt < 2 && !done; attempt++) {
        if ((frozenCount[seed] || 0) >= 3) { rec(`[${seed} ${mode}遍] attempt内跳过（冻结≥3）`); done = true; break; }
        rec(`[${seed} ${mode}遍] 开始（attempt ${attempt + 1}/2，set seed）`);
        await evlPage(SET_SEED_FN(seed));
        let obs;
        try {
          // URL 带唯一 query：绕过 bfcache（否则同 URL navigate 恢复旧文档，RANDSEED_JS 不重执行 → 状态漂移）
          obs = await Promise.race([
            gym.reset({ url: `http://127.0.0.1:8089/index.html?seed=${encodeURIComponent(seed)}&v=${Date.now()}-${attempt}-${rep}` }),
            new Promise((res, rej) => setTimeout(() => rej(new Error('reset wallclock 35s')), 35000))
          ]);
        } catch (e) {
          frozenCount[seed] = (frozenCount[seed] || 0) + 1;
          rec(`[${seed} ${mode}遍] reset 失败(${String(e.message).slice(0, 60)}) 重试(a${attempt + 1}) 冻结累计=${frozenCount[seed]}`);
          continue;
        }
        rec(`[${seed} ${mode}遍] me=${obs.name}`);
        let inGame = false;
        for (let i = 0; i < 30; i++) {
          const nm = await evlPage(`(function(){try{var g=window.game;return JSON.stringify({me:g&&g.me?(g.me.name1||g.me.name):null,hand:g&&g.me&&g.me.getCards?g.me.getCards('h').length:-1})}catch(e){return '{}'}})()`);
          let o = {}; try { o = JSON.parse(nm); } catch(e){}
          if ((o.hand || 0) > 0 && o.me) { rec(`[${seed} ${mode}遍] in-game ${nm}`); inGame = true; break; }
          await sleep(1300);
        }
        if (!inGame) { await evlPage(AUTO_ONLY_FN); }
        await evlPage(makeHook(mode));
        await evlPage(AUTO_ONLY_FN);
        let over = false, uc0 = 0, timeoutStreak = 0;
        const tWall = Date.now();
        const s0 = await evlPage(SNAP_FN); try { uc0 = JSON.parse(s0).uc; } catch(e){}
        let lastUc = uc0, lastHand = -1, lastRound = -1, lastChange = 0, lastKick = -99;
        for (let k = 0; k < 60; k++) {
          if (Date.now() - tWall > 45000) { rec(`[${seed} ${mode}遍 t=${k}s 墙钟45s上限 判弃]`); break; }
          await sleep(1000);
          const s = await evlPage(SNAP_FN);
          if (s === 'EVL-TIMEOUT' || s === 'NO-PAGE') {
            timeoutStreak++;
            if (timeoutStreak >= 1) { rec(`[${seed} ${mode}遍 t=${k}s 页面挂死(evl超时) 丢弃]`); break; }
            continue;
          }
          timeoutStreak = 0;
          let o = {}; try { o = JSON.parse(s); } catch(e){}
          if (o.over) { over = true; break; }
          const progressed = (o.uc || 0) !== lastUc || o.hand !== lastHand || o.round !== lastRound;
          if (progressed) lastChange = k;
          if (k - lastChange >= 10 && k - lastKick >= 10) { lastKick = k; await evlPage(AUTO_ONLY_FN); }
          if (k - lastChange >= 25 && !progressed) { rec(`[${seed} ${mode}遍 t=${k}s 冻结丢弃]`); break; }
          lastUc = o.uc || 0; lastHand = o.hand; lastRound = o.round;
        }
        const sEnd = await evlPage(SNAP_FN);
        let eo = {}; try { eo = JSON.parse(sEnd); } catch(e){}
        const iface = await evlPage(`(function(){try{return JSON.stringify(window.__nnPair)}catch(e){return '{}'}})()`);
        let ii = {}; try { ii = JSON.parse(iface); } catch(e){}
        if (!over || !ii.F) { frozenCount[seed] = (frozenCount[seed] || 0) + 1; rec(`[${seed} ${mode}遍] 无效(over=${over} F=${!!ii.F}) 重试(a${attempt + 1}) 冻结累计=${frozenCount[seed]}`); continue; }
        const r = { seed, mode, me: obs.name, F: ii.F, candN: ii.candN || 0, pickTag: ii.pickTag, uc: uc0 + '->' + (eo.uc || 0), victory: eo.victory };
        records.push(r); saveCollect();
        rec(`[${seed} ${mode}遍] F=${r.F.slice(0, 90)}... candN=${r.candN} pick=${r.pickTag} victory=${r.victory} uc=${r.uc}`);
        done = true;
      }
      if (!done) rec(`[${seed} ${mode}遍] 尝试全失败，留待下轮补跑`);
      } // for rep
    } // for mode
  } // for seed
  // 收尾判定（P99 件2 修正口径）：
//  - 配对键 = F + me 武将名（防不同武将与同 F 污染归因）
//  - 排除 candN<=1 退化配对（A/B 注同一张牌，tie 是同义反复）
//  - 三层分离：机制可行 / 信号存在（有效非 tie 对数，弱证据）/ 方向一致性（本档不报）
  const tri = { validPairs: 0, nonTiePairs: 0, pairRows: [] };
  const byK = {};
  for (const r of records) {
    const key = r.F + '|me:' + (r.me || '?');
    if (!byK[key]) byK[key] = { A: [], B: [], seeds: new Set(), me: r.me || '?' };
    byK[key].n = (byK[key].n || 0) + 1;
    byK[key].seeds.add(r.seed);
    if (r.mode === 'A') byK[key].A.push(r);
    else byK[key].B.push(r);
  }
  for (const [key, g] of Object.entries(byK)) {
    if (!g.A.length || !g.B.length) continue;
    // 排除退化：任一侧 candN<=1（注同一张牌，动作不可分）
    const minCand = Math.min(...g.A.map(x => x.candN || 0), ...g.B.map(x => x.candN || 0));
    if (minCand <= 1) { rec(`[退化剔除] F=${key.slice(0, 60)}... candN<=1，A/B 动作不可分，不计入有效配对`); continue; }
    tri.validPairs++;
    let tie = true;
    let diff = null;
    outer: for (const a of g.A) for (const b of g.B) { if (a.victory !== b.victory) { tie = false; diff = { a, b }; break outer; } }
    if (!tie) tri.nonTiePairs++;
    const a0 = g.A[0], b0 = g.B[0];
    tri.pairRows.push({ F: key.slice(0, 55), me: g.me, seeds: [...g.seeds].join(','), nA: g.A.length, nB: g.B.length, tie });
    rec(`[配对#${tri.validPairs}${tie ? '(tie)' : '(非tie)'}] me=${g.me} F=${key.slice(0, 55)}... seeds=${[...g.seeds].join(',')} A局=${g.A.length} B局=${g.B.length}`);
    if (diff) {
      rec(`    非tie证据: A(${diff.a.seed},victory=${diff.a.victory},pick=${diff.a.pickTag},candN=${diff.a.candN}) vs B(${diff.b.seed},victory=${diff.b.victory},pick=${diff.b.pickTag},candN=${diff.b.candN})`);
      // A 侧 n>=2 证据
      const aVics = g.A.map(x => String(x.victory));
      const bVics = g.B.map(x => String(x.victory));
      rec(`    A侧 reward=${aVics.join('/')} (n=${g.A.length}) | B侧 reward=${bVics.join('/')} (n=${g.B.length})`);
    } else {
      rec(`    tie样例: A(${a0.seed},victory=${a0.victory},pick=${a0.pickTag}) vs B(${b0.seed},victory=${b0.victory},pick=${b0.pickTag})`);
    }
  }
  rec(`=== 配对判定（修正口径） ===`);
  const nA = records.filter(r => r.mode === 'A').length;
  const nB = records.filter(r => r.mode === 'B').length;
  rec(`局=${records.length} (A=${nA}, B=${nB}) 全样本F=${Object.keys(byK).length} 有效配对=${tri.validPairs} 有效非tie=${tri.nonTiePairs}`);
  // 每对 A/B 各 n>=2 完整性
  const needMore = tri.pairRows.filter(p => p.nA < 2 || p.nB < 2);
  rec(`有效非tie中 A/B各n>=2 的配对数: ${tri.pairRows.filter(p => !p.tie && p.nA >= 2 && p.nB >= 2).length}（总有效非tie=${tri.nonTiePairs}）`);
  rec(`[conclusion-层1 机制] 有效配对=${tri.validPairs}（candN>1 排除退化）`);
  rec(`[conclusion-层2 信号] 有效非tie=${tri.nonTiePairs} 对（return 对单步动作敏感的弱证据；A/B各n>=2 完成度见上）`);
  rec(`[conclusion-层3 方向] 本档不报（样本够再测非tie占比/胜率差方向）`);
  const nonTieFull = tri.pairRows.filter(p => !p.tie && p.nA >= 2 && p.nB >= 2).length;
  if (tri.nonTiePairs >= 5 && nonTieFull >= tri.nonTiePairs) {
    rec('[conclusion 总] 有效非tie>=5 且 每对A/B各n>=2 → 配对机制可行且信号存在（Q2 第一步完成）');
  } else if (tri.validPairs > 0 && tri.nonTiePairs >= 1) {
    rec('[conclusion 总] 配对机制可行（有效配对=' + tri.validPairs + '，非tie=' + tri.nonTiePairs + '，非tie且n>=2满配=' + nonTieFull + '）→ 需非tie>=5，继续扩样本');
  } else if (tri.validPairs > 0 && tri.nonTiePairs === 0) {
    rec('[conclusion 总] 有效配对均 tie（candN>1 池）→ ≥1 非tie 未达，继续扩样本');
  } else {
    rec('[conclusion 总] 无有效配对（candN>1 条件或 F+me 键未碰撞）→ 继续补 seed');
  }
} catch (e) { rec('[ERROR] ' + e.message); }
finally { await gym.close(); }