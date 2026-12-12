// ============================================================
// p90_gym.mjs —— 真引擎（无名杀·琉璃版5.5）斗地主 2v1 gym 三件套
//   reset()                      → obs            （新对局，接管 game.me 座位）
//   legal_actions()              → Action[]       （真引擎当前离散候选）
//   step(actionId)               → {obs,reward,done,info}
//   assertNoHidden(obs)          → {ok,errs}      （隐藏信息隔离断言）
//
// 控制架构：
//   - me（game.me）决策：_status.auto=false 挂起，gym 注入 result 后 game.resume()
//   - 对手决策：临时 _status.auto=true + switchToAuto + game.resume()，
//     result 由真引擎内置规则 AI 填 —— 对手强度 = 规则 AI，不偷看
//   - bot.js 冲突处理：reset 后 __NN.ensureAuto=noop + __nn_loop='0'（bot.js 退场）
//   - 事件泵在 Node 侧轮询（不放行页面主线程忙等，引擎事件循环不受阻）
// 隐藏信息口径（沿 bot.js snap）：
//   others 只给 handCount（张数），不给手牌内容；deck 只给牌堆张数。
// ============================================================
import fs from 'node:fs';

const sleep = ms => new Promise(r => setTimeout(r, ms));

const BANNED = ['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换'];
const PRE = `window.__dirname='';
window.bannedExtensions = ${JSON.stringify(BANNED)};
if (!window.bannedExtensions.contains) window.bannedExtensions.contains = function(x){ return this.indexOf(x) >= 0; };
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
window.dcdAnim = { loadSpine:function(){return null;}, playSpine:function(){return null;}, stopSpine:function(){} };`;

// ---------- 页面内 helper（每文档可重新注入） ----------
const PAF = `
window.__gymH = (function(){
  function suitChar(su){ if(su==='spade')return 's'; if(su==='heart')return 'h'; if(su==='club')return 'c'; if(su==='diamond')return 'd'; if(su==='none')return 'n'; return ''; }
  function suitOf(c,p){ try{ var r=lib.get.suit(c,p||false); if(r) return r; }catch(e){} return c&&c.suit?c.suit:'none'; }
  function colorOf(c,p){ try{ var r=lib.get.color(c,p||false); if(r) return r; }catch(e){} return c&&c.color?c.color:'none'; }
  function nameOf(c,p){ try{ var r=lib.get.name(c,p||false); if(r) return String(r); }catch(e){} return c&&c.name?String(c.name):'?'; }
  function numberOf(c,p){ try{ var r=lib.get.number(c,p===undefined?false:p); if(typeof r==='number') return r; if(r===null) return null; }catch(e){} var n=c&&c.number; return typeof n==='number'?n:null; }
  function valueOf(c,p){ try{ var r=lib.get.value(c,p||false); if(typeof r==='number'&&isFinite(r)) return Math.round(r*10)/10; }catch(e){} return null; }
  function usefulOf(c,p){ try{ var r=lib.get.useful(c,p||false); if(typeof r==='number'&&isFinite(r)) return Math.round(r*10)/10; }catch(e){} return null; }
  function cardTag(c,p){ if(!c) return '?'; if(typeof c==='string') return c; var t=nameOf(c,p); var num=numberOf(c,p); t += num===null?'x':num; var su=suitChar(suitOf(c,p)); t += su; if(su==='n'){ var col=colorOf(c,p); if(col==='red') t+='r'; else if(col==='black') t+='b'; } return t; }
  function historyOf(x,key){ try{ if(!x||!Array.isArray(x.actionHistory)) return []; var out=[]; for(var i=0;i<x.actionHistory.length;i++){ var b=x.actionHistory[i]; var arr=b&&b[key]; if(arr){ for(var j=0;j<arr.length;j++) out.push(arr[j]); } } return out; }catch(e){ return []; } }
  function lastUseOf(x){ try{ var arr=historyOf(x,'useCard'); if(!arr.length) return null; var h=arr[arr.length-1]; return { c:cardTag(h.card,x), t:(h.targets||[]).map(function(t){ return t&&t.name?t.name:'?'; }) }; }catch(e){ return null; } }
  function usedCardsOf(x){ try{ var f=function(arr,n){ return arr.slice(-n).map(function(h){ return h&&h.card?cardTag(h.card,x):'?'; }); }; return { used:f(historyOf(x,'useCard'),24), resp:f(historyOf(x,'respond'),12) }; }catch(e){ return { used:[], resp:[] }; } }
  function marksOf(x){ try{ var st=x.storage||{}, out={}; for(var k in st){ if(typeof st[k]==='number'&&st[k]>0) out[k]=st[k]; } return out; }catch(e){ return {}; } }
  function skillsOf(p){ try{ var all=p.getSkills?p.getSkills():[]; return all.filter(function(sk){ try{ var info=lib.skill&&lib.skill[sk]; return !(info&&info.equipSkill); }catch(e){ return true; } }).slice(0,12); }catch(e){ return []; } }
  function snap(){ try{
    var g=window.game, p=g.me, st=window._status;
    if(!p||!p.getCards) return null;
    var others=(g.players||[]).filter(function(x){ return x!==p; }).map(function(x){ return {
      name:x.name, hp:x.hp, maxHp:x.maxHp, handCount:x.countCards?x.countCards('h'):null,
      identity:x.identity||null, dead:x.isDead?x.isDead():false,
      turned:x.isTurnedOver?x.isTurnedOver():false, linked:x.isLinked?x.isLinked():false,
      marks:marksOf(x),
      equips:(x.getCards('e')||[]).map(function(c){ return nameOf(c,x); }),
      judge:(x.getCards('j')||[]).map(function(c){ return c.name; }),
      used:usedCardsOf(x).used, resp:usedCardsOf(x).resp, lastUsed:lastUseOf(x)
    }; });
    return {
      gid:(localStorage.getItem('__nn_games')||0),
      seat:g.players.indexOf(p), name:p.name,
      hp:p.hp, maxHp:p.maxHp, identity:p.identity||null,
      turned:p.isTurnedOver?p.isTurnedOver():false, linked:p.isLinked?p.isLinked():false,
      marks:marksOf(p),
      hand:(p.getCards('h')||[]).map(function(c){ return { name:nameOf(c,p), number:numberOf(c,p), suit:suitOf(c,p), type:c.type, v:valueOf(c,p), u:usefulOf(c,p) }; }),
      equips:(p.getCards('e')||[]).map(function(c){ return { name:nameOf(c,p), number:numberOf(c,p), suit:suitOf(c,p) }; }),
      judge:(p.getCards('j')||[]).map(function(c){ return c.name; }),
      used:usedCardsOf(p).used, resp:usedCardsOf(p).resp, lastUsed:lastUseOf(p),
      skills:skillsOf(p),
      round:g.roundNumber, phase:g.phaseNumber,
      event:(st.event&&st.event.name)?String(st.event.name):null,
      deck:(function(){ try{ return ui.cardPile?ui.cardPile.childNodes.length:null; }catch(e){ return null; } })(),
      others:others
    };
  }catch(e){ return null; } }
  function topEvent(){ try{ return window._status&&_status.event?_status.event:null; }catch(e){ return null; } }
  function decisionState(){ try{
    var st=window._status; if(!st) return {over:false, pending:false, reason:'no-status'};
    if(st.over) return {over:true, victory:!!st.victory, pending:false, reason:'over'};
    // headless 下 imchoosing/paused 可能其一不置（UI 差异）；有任一即视为挂起候选
    if(!st.imchoosing&&!st.paused){ return {over:false, pending:false, reason:'no-pending'}; }
    var ev=st.event;
    var ctl = window.__gymControlTarget || (window.game&&game.me) || null;
    var isMine = !!(ev && ev.player && ev.player == ctl);
    return {over:false, pending:true, evName:ev?ev.name:'?', player:(ev&&ev.player&&ev.player.name)?ev.player.name:'?', isMine:isMine, finished:!!(ev&&ev.finished), hasResult:!!(ev&&ev.result!==undefined), reason:'pending'};
  }catch(e){ return {over:false, pending:false, reason:'ERR '+e.message}; } }
  function useSeat(nameSel){ try{
    var g=window.game; if(!g||!g.players) return 'no-game';
    var target=null;
    if(typeof nameSel==='number'){ target=g.players[nameSel]; }
    else { target=(g.players||[]).filter(function(p){ return p&&(p.name===nameSel); })[0]; }
    if(!target) return 'no-player:'+nameSel;
    window.__gymControlTarget=target;
    // 引擎判定链源码确证：
    //   事件 isMine()（game.js L32247）= this.player==game.me && !_status.auto && …（硬编码 game.me）
    //   player.isUnderControl()（L29345）无参默认仅 game.me/self
    // → patch 事件原型 isMine 指向控制目标：目标座位挂起等外部注入，
    //   原 game.me 与非目标座位退回内置 AI（不再按 game.me 挂起）。
    //   这是「任意座位可被外部策略接管」的机制面（self-play 逐座位接管接口）。
    try{
      if(window.lib&&lib.element&&lib.element.event){
        lib.element.event.isMine=function(){
          return (this.player&&this.player===window.__gymControlTarget&&!_status.auto&&!this.player.isMad()&&!game.notMe);
        };
      }
    }catch(e){ return 'ERR patch:'+e.message; }
    try{ _status.auto=false; }catch(e){}
    return 'held:'+target.name;
  }catch(e){ return 'ERR '+e.message; } }
  function forwardOpponent(){ try{
    _status.auto = true;
    var ev=window._status.event;
    if(ev&&typeof ev.switchToAuto==='function'){ try{ ev.switchToAuto(); }catch(e){} }
    if(ev&&ev._Ai!==true) ev._Ai=true;
    try{ if(window.game&&game.resume) game.resume(); }catch(e){}
    return 'forwarded';
  }catch(e){ return 'ERR '+e.message; } }
  function enumActions(){ try{
    var ev=window._status.event; if(!ev) return [];
    if(!/^choose/.test(ev.name||'')){
      // P100件2：非 choose 前缀的挂起（技能/结算子事件如 huogong）给取消候选兜底推进，
      // 否则该挂起永远无候选 → 对局死锁不终局。取消经 injectMe unsupported→fallback finish 结束事件。
      return [{ kind:'raw', id:'cancel', desc:'[取消]' }];
    }
    var g=window.game, me=g.me;
    if(ev.name==='chooseButton'){
      // 防御：buttons 可能是 null/空（响应类事件的部分状态），给取消候选兜底推进
      const btns = ev.buttons && ev.buttons.length ? ev.buttons : [];
      var out=(btns).map(function(b,i){ return { kind:'button', id:i, desc:(function(){ if(!b) return '?'; if(typeof b==='string') return b; if(b.link) return String(b.link); if(b.name&&b.number!==undefined) return String(b.name)+b.number; if(b.name) return String(b.name); return '?'; })() }; });
      out.push({ kind:'button', id:'cancel', desc:'[取消]' });
      return out;
    }
    if(ev.name==='chooseControl'){
      var choicesArr = Array.isArray(ev.choices) ? ev.choices : [];
      var out2=choicesArr.map(function(c,i){ return { kind:'control', id:i, desc:String(c) }; });
      // headless 兜底：choices 为空时给取消候选（引擎部分控制选择在无 UI 下 choices 未填充）
      if(!out2.length || ev.cancelable) out2.push({ kind:'control', id:'cancel', desc:'[取消]' });
      return out2;
    }
    if(ev.name==='chooseBool'){ return [{kind:'bool',id:0,desc:'是'},{kind:'bool',id:1,desc:'否'}]; }
    if(ev.name==='chooseTarget'){
      var out3=(g.players||[]).map(function(p,i){ return { kind:'target', id:i, desc:p.name+(p.isDead?'(死)':'') }; });
      if(ev.cancelable!==false) out3.push({ kind:'target', id:-1, desc:'[取消]' });
      return out3;
    }
    if(ev.name==='chooseToUse'){
      // P99件3：撤回目标类剔除（v6 靠剔排除 timeout 非真修）——全类型候选提供
      var cards=(me.getCards('h')||[]).filter(function(c){ try{ if(!ev.filterCard) return true; return ev.filterCard(c, me); }catch(e){ return true; } });
      var seen={};
      var out4=cards.map(function(c){ var tag=cardTag(c, me); var k=tag; seen[k]=(seen[k]||0)+1; if(seen[k]>1) k=tag+'#'+(seen[k]-1); return { kind:'card', id:k, desc:tag }; });
      (ev.buttons||[]).forEach(function(b,i){ out4.push({ kind:'skillbtn', id:'b'+i, desc:(b&&(b.link||b.name))?String(b.link||b.name):('按钮'+i) }); });
      // 出牌阶段：总要有「不出」出口（手牌打空时尤其如此）
      out4.push({ kind:'card', id:'cancel', desc:'[取消]' });
      return out4;
    }
    if(ev.name==='chooseCard'||ev.name==='chooseToDiscard'||ev.name==='chooseToRespond'){
      var hc=(me.getCards('h')||[]).filter(function(c){ try{ if(!ev.filterCard) return true; return ev.filterCard(c, me); }catch(e){ return true; } });
      var seen2={};
      var out5=hc.map(function(c){ var tag=cardTag(c, me); var k=tag; seen2[k]=(seen2[k]||0)+1; if(seen2[k]>1) k=tag+'#'+(seen2[k]-1); return { kind:'card', id:k, desc:tag }; });
      if(ev.cancelable) out5.push({ kind:'card', id:'cancel', desc:'[取消]' });
      return out5;
    }
    return [{ kind:'raw', id:0, desc:'unknown:'+ev.name }];
  }catch(e){ return [{ kind:'raw', id:0, desc:'ERR '+e.message }]; } }
  function injectMe(action){ try{
    var ev=window._status.event; if(!ev) return 'no-ev';
    var g=window.game, me=g.me;
    var aid = (typeof action==='object'&&action!==null)?action.id:action;
    var resume = function(){ try{ if(window.game&&game.resume) game.resume(); }catch(e){} };
    var markInj = function(kind){ try{ window.__lastInj={t:ev.name, kind:kind, result:(ev.result!==undefined&&ev.result!==null)?JSON.stringify(ev.result).slice(0,90):'null', finished:!!ev.finished}; }catch(e){} };
    if(ev.name==='chooseBool'){ ev.result={ bool: aid===1 }; markInj('bool'); resume(); }
    else if(ev.name==='chooseButton'){ if(aid==='cancel'||aid<0){ ev.result={ bool:false }; } else { ev.result={ buttons:[ev.buttons[aid]], index:aid, bool:true }; } markInj('button'); resume(); }
    else if(ev.name==='chooseControl'){ if(aid==='cancel'||aid<0){ ev.result={ control:'cancel2' }; } else { ev.result={ control:ev.choices[aid], index:aid }; } markInj('control'); resume(); }
    else if(ev.name==='chooseTarget'){
      if(aid==='cancel'||aid<0){ ev.result={ bool:false }; markInj('target-cancel'); resume(); }
      else {
        // 官方机制：ai 分支 processAI 可替换 → 注入指定目标后走 ai 分支提交
        ev.processAI = (function(target){ return function(evt){ evt.result={ targets:[target], bool:true }; return true; }; })(g.players[aid]);
        ev.result='ai';
        if(typeof ev.switchToAuto==='function'){ try{ ev.switchToAuto(); }catch(e){} }
        markInj('target'); resume();
      }
    }
    else if(ev.name==='chooseToUse'){
      if(aid==='cancel'){ ev.result={ bool:false }; markInj('touse-cancel'); resume(); }
      else if(String(aid).indexOf('b')===0){ var bi=parseInt(String(aid).slice(1),10); ev.result={ buttons:[ev.buttons[bi]], index:bi, bool:true }; markInj('touse-btn'); resume(); }
      else {
        // 官方机制：chooseToUse 的 ai 分支用 ai1（选牌计分）+ ai2（选目标计分）→ ok() 提交。
        // 注入 = 替换 ai1/ai2 让目标牌/目标玩家得唯一高分，其余负分。
        var parts=String(aid).split('#'); var tag=parts[0]; var n=parseInt(parts[1]||'0',10);
        var matches=me.getCards('h').filter(function(c){ try{ if(!ev.filterCard) return true; return ev.filterCard(c, me); }catch(e){ return true; } }).filter(function(c){ return cardTag(c, me)===tag; });
        var card=matches[n]; if(!card) return 'bad-card:'+aid;
        // P99件3：撤回 notarget-cancel（v6 靠取消规避非真修）——纯 ai1/ai2 注入全类型
        ev.ai1=(function(want){ return function(c){ return c===want?100:-1; }; })(card);
        ev.ai2=function(){ return 1; };
        ev.result='ai';
        if(typeof ev.switchToAuto==='function'){ try{ ev.switchToAuto(); }catch(e){} }
        markInj('touse'); resume();
      }
    }
    else if(ev.name==='chooseCard'||ev.name==='chooseToDiscard'||ev.name==='chooseToRespond'){
      if(aid==='cancel'){ ev.result={ bool:false }; markInj('card-cancel'); resume(); }
      else {
        // P100件3（判据一成立）：directresult 在事件挂起后设不被消费（content step0 消费点已过）→ 改直设 ev.result
        var parts2=String(aid).split('#'); var tag2=parts2[0]; var n2=parseInt(parts2[1]||'0',10);
        var matches2=me.getCards('h').filter(function(c){ try{ if(!ev.filterCard) return true; return ev.filterCard(c, me); }catch(e){ return true; } }).filter(function(c){ return cardTag(c, me)===tag2; });
        var card2=matches2[n2]; if(!card2) return 'bad-card:'+aid;
        ev.result={ cards:[card2], bool:true };
        if(typeof ev.switchToAuto==='function'){ try{ ev.switchToAuto(); }catch(e){} }
        markInj('card'); resume();
      }
    }
    else { markInj('unsupported'); return 'unsupported:'+ev.name; }
    return 'injected';
  }catch(e){ return 'ERR '+e.message; } }
  return { snap:snap, decisionState:decisionState, forwardOpponent:forwardOpponent, enumActions:enumActions, injectMe:injectMe, topEvent:topEvent, useSeat:useSeat };
})();
`;

// ---------- 隐藏信息隔离断言（Node 侧） ----------
// 隐藏信息口径：对手「当前手牌内容」不可见；公开信息允许
//   （血量/张数/身份/装备/判定区/已用牌历史 used/resp/lastUsed —— 沿 bot.js snap）
// 检查分层：
//   结构层：others 无手牌内容键（hand/cards/...）、handCount/deck 为数字；
//   字段层：others 键集合限定于公开 schema（防未来加键泄漏）；
//   值层：used/resp/lastUsed 为 SCHEMA 白名单校验（限制值的形状：used/resp 必须是
//         tag 字符串数组、lastUsed 必须是 {c:string, t:array}），而非黑名单
//         （试图「排除已知手牌标签」——黑名单会被新泄露渠道绕过，不使用黑名单逻辑）。
export function assertNoHidden(obs) {
  const errs = [];
  if (!obs || typeof obs !== 'object') return { ok:false, errs:['obs is null/not-object'] };
  if (!obs.hand || !Array.isArray(obs.hand)) errs.push('own hand must be array');
  if (!Array.isArray(obs.others)) return { ok:false, errs:['others missing'] };
  const publicKeys = new Set(['name','hp','maxHp','handCount','identity','dead','turned','linked','marks','equips','judge','used','resp','lastUsed']);
  obs.others.forEach((o, i) => {
    if (!o || typeof o !== 'object') { errs.push(`others[${i}] not object`); return; }
    // 结构层：手牌内容键不得出现
    for (const leak of ['hand','cards','cardList','cardNames','handCardNames','handCards']) {
      if (leak in o) errs.push(`others[${i}] leaks field "${leak}"`);
    }
    // 字段层：只允许公开 schema 键
    for (const k of Object.keys(o)) {
      if (!publicKeys.has(k)) errs.push(`others[${i}] unexpected public-schema key "${k}"`);
    }
    if (typeof o.handCount !== 'number') errs.push(`others[${i}].handCount not number (=${JSON.stringify(o.handCount)})`);
    // 值层：公开历史必须是「已打出的牌 tag 数组 / 最后使用 {c,t}」形态，
    //       不允许出现「手牌快照」形态（对象含 name+number+suit 三件套）
    if (Array.isArray(o.used)) { for (const u of o.used) if (u && typeof u === 'object') errs.push(`others[${i}].used contains object, expected tag string`); }
    else errs.push(`others[${i}].used not array`);
    if (Array.isArray(o.resp)) { for (const u of o.resp) if (u && typeof u === 'object') errs.push(`others[${i}].resp contains object, expected tag string`); }
    else errs.push(`others[${i}].resp not array`);
    if (o.lastUsed !== null && o.lastUsed !== undefined) {
      if (typeof o.lastUsed !== 'object' || Array.isArray(o.lastUsed)) errs.push(`others[${i}].lastUsed must be object {c,t}`);
      else {
        if (typeof o.lastUsed.c !== 'string') errs.push(`others[${i}].lastUsed.c not tag string`);
        if (!Array.isArray(o.lastUsed.t)) errs.push(`others[${i}].lastUsed.t not array`);
      }
    }
    // 组合层：used+resp 是公开行为历史，不得携带手牌关系标签
    const joined = JSON.stringify(o.used || []).concat(JSON.stringify(o.resp || []));
    if (/hand|手牌|held/.test(joined)) errs.push(`others[${i}] public history encodes hand-relation`);
  });
  if (typeof obs.deck !== 'number') errs.push(`deck must be count-number, got ${JSON.stringify(obs.deck)}`);
  return { ok: errs.length === 0, errs };
}

// ---------- gym 类 ----------
export async function createGym({ cdpPort = 9222, pageUrl = 'http://127.0.0.1:8089/index.html', pollMs = 100, logTo = null, opponentPolicy = null, autoAssertHidden = true, holdSeat = null, extraPreSource = null, mode = 'doudizhu' } = {}) {
  // opponentPolicy 契约：对手决策可替换槽位（self-play 留口）。
  //   默认 null = 真引擎内置规则 AI（engine auto）。
  //   后续可注入 { decide: async (opponentsObs) => ({kind:'target', id}) }：
  //     返回 null/engine → 走引擎 auto；返回动作 → gym 按注入格式代打该对手。
  //   当前实现仅执行 engine 路径（对手=固定规则 AI），槽位接口已留。
  const out = logTo ? (line => fs.appendFileSync(logTo, line + '\n')) : (() => {});
  let ws, id = 0; const pending = new Map();
  const send = (method, params = {}) => new Promise((res, rej) => {
    const i = ++id;
    const t = setTimeout(() => { if (pending.has(i)) { pending.delete(i); rej(new Error('cdp-timeout ' + method)); } }, 25000);
    pending.set(i, m => { clearTimeout(t); res(m); });
    ws.send(JSON.stringify({ id: i, method, params }));
  });
  const evl = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true });
    if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0, 200);
    return r.result && r.result.result ? r.result.result.value : 'NULL';
  };

  // 页面选择/新建
  try {
    const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
    const page = list.find(t => t.type === 'page' && (t.url === 'about:blank' || t.url.indexOf('127.0.0.1:8089') !== -1));
    if (page) {
      ws = new WebSocket(page.webSocketDebuggerUrl);
    }
  } catch (e) {}
  if (!ws) {
    const r = await fetch(`http://127.0.0.1:${cdpPort}/json/new?about:blank`, { method: 'PUT' });
    const j = await r.json();
    ws = new WebSocket(j.webSocketDebuggerUrl);
  }
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
  await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 6000); });
  await send('Runtime.enable'); await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE + (extraPreSource || '') });

  // ---------- reset ----------
  async function reset({ targetGames = 200, url = null } = {}) {
    const navUrl = url || pageUrl;
    out('[reset] navigate ' + navUrl);
    await send('Page.navigate', { url: navUrl });
    let libOk = false;
    for (let i = 0; i < 45; i++) {
      await sleep(1500);
      const s = await evl(`JSON.stringify({lib:typeof window.__nn_lib, dev:(function(){try{return window.__nn_lib?__nn_lib.config.dev:'?'}catch(e){return 'ERR'}})(), game:typeof window.game})`);
      let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
      if (o.lib === 'object' && o.dev === true) { libOk = true; break; }
    }
    if (!libOk) throw new Error('engine not ready in reset');
    out('[reset] engine ready, set '+mode+'+directstart');
    await evl(`(() => { try { if (window.__nn_game && __nn_game.saveConfig) { __nn_game.saveConfig('mode','${mode}'); __nn_game.saveConfig('forbid_videoAnimation', true); __nn_game.saveConfig('extension_AI优化_enable', true); } if (window.lib && lib.config) lib.config.forbid_videoAnimation = true; } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('__nn_games','0'); localStorage.setItem('__nn_loop','1'); return 'ok'; })()`);
    out('[reset] inject page helpers + reload');
    await evl(PAF);
    await send('Page.reload', {});
    // 等对局开始（players 建立即算；P89 实证 directstart+auto 自动续到发牌/出牌）
    let inGame = false;
    for (let i = 0; i < 120; i++) {
      // 保持 auto=true：directstart 开局/选将由引擎自动完成（含 switchToAuto 恢复）
      await evl(`(() => { try { if (typeof _status!=='undefined') _status.auto = true; var ev=_status.event; if(ev&&typeof ev.switchToAuto==='function'){ try{ ev.switchToAuto(); }catch(e){} } if(window.game&&game.loop) game.loop(); if(window.game&&game.resume) game.resume(); } catch(e){} return ''; })()`).catch(() => {});
      await sleep(1000);
      const s = await evl(`(() => { try { const g=window.game; const o = { players:g&&g.players?g.players.length:-1, me:g&&g.me?(g.me.name1||g.me.name||'?'):'-', hand:g&&g.me&&g.me.countCards?g.me.countCards('h'):-1, over:(typeof _status!=='undefined')?!!_status.over:false }; return JSON.stringify(o); } catch(e){ return '{}'; } })()`);
      let o = {}; try { o = JSON.parse(s); } catch (e) { o = {}; }
      if ((o.players || 0) > 0 && o.me && o.me !== '-' && !o.over) { inGame = true; out('[reset] inGame players=' + o.players + ' me=' + o.me + ' hand=' + (o.hand ?? -1)); break; }
      if (i % 10 === 9) out('[reset] wait-game ' + s);
    }
    if (!inGame) throw new Error('game did not start in reset');
    // bot.js 退场 + auto=false（接管 me）；初始化控制目标 = game.me
    await evl(`(() => { try { if (window.__NN) { window.__NN.ensureAuto = function(){}; } localStorage.setItem('__nn_loop','0'); if (typeof _status!=='undefined') _status.auto = false; window.__gymControlTarget = window.game && game.me ? game.me : null; } catch(e){} return 'ok'; })()`);
    await evl(PAF); // reload 后 helper 丢失，重挂
    // 开局即接管指定座位（对局伊始 patch，影响其后全部新事件；目标座位整个对局外部主控）
    if (holdSeat) {
      const hr = await evl(`(() => { try { const h = window.__gymH; if (!h) return 'no-helper'; return h.useSeat(${JSON.stringify(holdSeat)}); } catch(e){ return 'ERR '+e.message; } })()`);
      out('[reset] holdSeat: ' + hr);
    }
    // 事件泵：到第一个控制目标挂起决策点
    const first = await pumpUntilMe(targetGames, 180000);
    if (!first.ok) throw new Error('no me decision point: ' + first.reason);
    const obs = await obsNow();
    return obs;
  }

  // 事件泵：放行引擎（对手事件转发 AI），直到 me 挂起决策点或 over
  async function pumpUntilMe(targetGames, timeoutMs = 120000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeoutMs) {
      const sRaw = await evl(`(() => { try {
        const st = window._status; if (!st) return 'no-status';
        if (st.over) return JSON.stringify({kind:'over', victory:!!st.victory});
        if (!st.imchoosing && !st.paused) return JSON.stringify({kind:'busy'});
        const ev = st.event;
        const nm = ev && ev.name ? ev.name : '?';
        const isDecision = /^choose/.test(nm);
        const isMe = !!(ev && ev.player && ev.player == game.me);
        const fin = !!(ev && ev.finished);
        const hasRes = !!(ev && ev.result !== undefined);
        return JSON.stringify({kind:'pending', nm, isDecision, isMe, fin, hasRes, p:(ev&&ev.player&&ev.player.name)?ev.player.name:'?'});
      } catch(e){ return JSON.stringify({kind:'ERR', msg:e.message}); } })()`);
      let d = {}; try { d = JSON.parse(sRaw); } catch (e) { d = { kind: 'ERR', msg: sRaw }; }
      if (d.kind === 'over') return { ok:false, reason:'over', victory: d.victory, over: true };
      if (d.kind === 'ERR' || d.kind === 'no-status') { await sleep(pollMs); continue; }
      if (d.kind === 'busy') { await sleep(pollMs); continue; }
      // pending 但非决策事件（useCard 结算暂停等）→ resume 放行引擎原生流程
      if (!d.isDecision) {
        await evl(`(() => { try { if (window.game && game.resume) game.resume(); } catch(e){} return ''; })()`);
        await sleep(80);
        continue;
      }
      // 决策事件
      if (d.fin || d.hasRes) { await sleep(pollMs); continue; } // 已被 AI 处理/正被处理
      // 决策分派：
      //   ev.player === 控制目标座位：
      //     若控制目标 === game.me → 返回给 gym.step（主策略经 legalActions/step 注入）
      //     若控制目标为别座（useSeat 接管）→ opponentPolicy.decide（带 actions 候选列表）
      const ctl = await evl(`(() => { try { return window.__gymControlTarget ? __gymControlTarget.name : (window.game&&game.me?game.me.name:'?'); } catch(e){ return '?'; } })()`);
      const ctlIsMe = await evl(`(() => { try { return String(window.__gymControlTarget === (window.game&&game.me)); } catch(e){ return 'false'; } })()`);
      if (d.isMe) {
        // 确保 auto=false（防竞态残留）
        await evl(`(() => { try { _status.auto = false; } catch(e){} return ''; })()`);
        if (ctlIsMe === 'true') return { ok:true, type: d.nm };   // 主策略接管
        // 控制目标为别座：交 opponentPolicy（带合法动作列表）
        const actionsRaw = await evl(`(() => { try { const h = window.__gymH; if (!h) return '[]'; return JSON.stringify(h.enumActions()); } catch(e){ return '[]'; } })()`);
        let oppActs = []; try { oppActs = JSON.parse(actionsRaw); } catch (e) { oppActs = []; }
        const oppDesc = Object.assign({}, d, { ctl, actions: oppActs });
        let oppAct = null;
        if (opponentPolicy && typeof opponentPolicy.decide === 'function') oppAct = await opponentPolicy.decide(oppDesc);
        if (oppAct && oppAct !== 'engine' && oppAct !== null && oppAct.id !== undefined) {
          const inj = await evl(`(() => { try { const h = window.__gymH; if (!h) return 'no-helper'; return h.injectMe(${JSON.stringify(oppAct.id)}); } catch(e){ return 'ERR '+e.message; } })()`);
          await sleep(120);
          await evl(`(() => { try { _status.auto = false; } catch(e){} return ''; })()`);
          if (typeof inj === 'string' && inj.indexOf('bad-card') === 0) { await evl(`(() => { try { const ev = _status.event; if (ev && typeof ev.finish === 'function') ev.finish(); } catch(e){} return ''; })()`); }
          continue;
        }
        // opp 返回 engine/null → 转发内置规则 AI
        await evl(`(() => { try { _status.auto = true; const ev = _status.event; if (ev && typeof ev.switchToAuto === 'function') { try { ev.switchToAuto(); } catch(e){} } if (ev && ev._Ai !== true) ev._Ai = true; if (window.game && game.resume) game.resume(); } catch(e){} return ''; })()`);
        await sleep(150);
        await evl(`(() => { try { _status.auto = false; } catch(e){} return ''; })()`);
        continue;
      }
      // 非控制目标座位：引擎内置规则 AI（不挂起，isMine 已 patch → 无选手位事件到此）
      await evl(`(() => { try { _status.auto = true; const ev = _status.event; if (ev && typeof ev.switchToAuto === 'function') { try { ev.switchToAuto(); } catch(e){} } if (ev && ev._Ai !== true) ev._Ai = true; if (window.game && game.resume) game.resume(); } catch(e){} return ''; })()`);
      await sleep(150);
      await evl(`(() => { try { _status.auto = false; } catch(e){} return ''; })()`);
    }
    // 超时前复检：对局可能已结束但 over 事件在结算序列中稍后置位
    const sOver = await evl(`(() => { try { const st = window._status; return JSON.stringify({over: !!(st&&st.over), victory: !!(st&&st.victory), deadAll: (window.game&&game.players)?game.players.every(function(p){return p.isDead?p.isDead():false;}):false}); } catch(e){ return '{}'; } })()`);
    let oOver = {}; try { oOver = JSON.parse(sOver); } catch (e) { oOver = {}; }
    if (oOver.over || oOver.deadAll) return { ok:false, reason:'over', victory: !!oOver.victory, over: true };
    return { ok: false, reason: 'timeout' };
  }

  async function obsNow() {
    let s = await evl(`(() => { try { return window.__gymH ? JSON.stringify(__gymH.snap()) : null; } catch(e){ return null; } })()`);
    let obs = null; try { if (s && s.indexOf('EXC') !== 0 && s !== 'null' && s !== null) obs = JSON.parse(s); } catch (e) { obs = null; }
    if (!obs) { // helper 未挂（reload 后）→ 重注入
      await evl(PAF);
      s = await evl(`(() => { try { return window.__gymH ? JSON.stringify(__gymH.snap()) : null; } catch(e){ return null; } })()`);
      try { if (s && s.indexOf('EXC') !== 0 && s !== 'null' && s !== null) obs = JSON.parse(s); } catch (e) { obs = null; }
    }
    if (obs) {
      obs.decision = (await decisionNow());
      // 隐藏信息断言自动挂在每次 obs 生成路径上（reset / step 后都会跑）
      // fail-fast：断言失败直接抛错 —— 训练循环不读 _noHidden 也会被中断，杜绝静默漏检
      if (autoAssertHidden) {
        const a = assertNoHidden(obs);
        if (!a.ok) {
          obs._noHidden = { ok: false, errs: a.errs };
          throw new Error('hidden-leak: ' + a.errs.slice(0, 3).join(' | '));
        }
        obs._noHidden = { ok: true, errs: [] };
      }
    }
    return obs;
  }

  async function decisionNow() {
    const s = await evl(`(() => { try { const h = window.__gymH; if (!h) return null; return JSON.stringify(h.decisionState()); } catch(e){ return null; } })()`);
    try { return s ? JSON.parse(s) : null; } catch (e) { return null; }
  }

  // ---------- legal_actions ----------
  async function legalActions() {
    const s = await evl(`(() => { try { const h = window.__gymH; if (!h) return '[]'; const d = h.decisionState(); if (d.over) return '[]'; if (!d.pending) return '[]'; if (d.isMine !== true) return '[]'; return JSON.stringify(h.enumActions()); } catch(e){ return '[]'; } })()`);
    try { return JSON.parse(s); } catch (e) { return []; }
  }

  // ---------- step ----------
  async function step(actionId) {
    const injected = await evl(`(() => { try { const h = window.__gymH; if (!h) return 'no-helper'; return h.injectMe(${JSON.stringify(actionId)}); } catch(e){ return 'ERR '+e.message; } })()`);
    if (typeof injected === 'string' && (injected.indexOf('bad-card') === 0 || injected === 'no-helper' || injected === 'unsupported:' || injected.indexOf('ERR') === 0)) {
      // 注入失败：危险动作（非法卡/不支持）→ 用取消兜底
      await evl(`(() => { try { const ev = _status.event; if (ev && typeof ev.finish === 'function') ev.finish(); else if (ev) { ev.result = { bool:false }; if (window.game) game.resume(); } } catch(e){} return ''; })()`);
      const obs = await obsNow(); const d = obs.decision || {};
      return { obs, reward: 0, done: false, info: { injected, fallback: 'cancel' } };
    }
    // 泵到下一个 me 决策点或 over（P99件2：120s→15s→40s；目标类use结算窗口需更长才到下一me决策）
    const r = await pumpUntilMe(200, 40000);
    const obs = await obsNow();
    if (r.ok) return { obs, reward: 0, done: false, info: { injected, nextType: r.type } };
    if (r.over) {
      // reward = 终局 ±1：最小闭环信号（验证链路收益），不是训练信号。
      // 下一档用作策略更新前必须先定 credit assignment / reward shaping
      // （2v1 农民侧单局单信号，credits 无法归到具体决策步）。
      const reward = r.victory ? +1 : -1;
      return { obs, reward, done: true, info: { injected, victory: r.victory, over: true } };
    }
    // 超时/异常：对局未结束，done=false（不应误报终局）
    return { obs, reward: 0, done: false, info: { injected, reason: r.reason } };
  }

  async function close() { try { ws.close(); } catch (e) {} }

  // useSeat(name|index)：把 gym 控制权从当前座位切到另一个座位（含对手座位）。
  // 之后的 legal_actions/step 作用于该座位；其余座位回到引擎内置 AI。
  // 这是「对手策略可替换 / 逐座位自我对弈」的机制接口。
  async function useSeat(nameSel) {
    const r = await evl(`(() => { try { const h = window.__gymH; if (!h) return 'no-helper'; return h.useSeat(${JSON.stringify(nameSel)}); } catch(e){ return 'ERR '+e.message; } })()`);
    if (typeof r === 'string' && r.indexOf('held:') === 0) {
      await evl(`(() => { try { _status.auto = false; } catch(e){} return ''; })()`);
    }
    return r;
  }

  // playUntilOver(timeoutMs)：接管非 me 座位后驱动事件泵直到终局。
  // 期间该座位的每次决策由 opponentPolicy.decide（带 actions 候选列表）自动注入，
  // 其余座位（含原 game.me）回到引擎内置 AI。返回 {done, victory, ...}。
  async function playUntilOver(timeoutMs = 240000) {
    const r = await pumpUntilMe(99, timeoutMs);
    const obs = await obsNow();
    if (r.over) return { done: true, victory: r.victory, obs };
    if (r.ok) return { done: false, reason: 'pending:' + r.type, obs };
    return { done: false, reason: r.reason, obs };
  }

  return { reset, legalActions, step, useSeat, playUntilOver, getDecision: decisionNow, close, assertNoHidden };
}