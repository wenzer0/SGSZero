const http = require('http');
const fs = require('fs');
const path = require('path');
// 无名杀本体目录（resources/app）。用环境变量 NONAME_APP 指定，换机器不用改代码：
//   Windows:      set NONAME_APP=D:\Games\noname\resources\app
//   macOS/Linux:  export NONAME_APP=/opt/noname/resources/app
if (!process.env.NONAME_APP) {
  console.error('[p87] 缺少环境变量 NONAME_APP（应指向无名杀的 resources/app 目录）');
  process.exit(1);
}
const ROOT = path.resolve(process.env.NONAME_APP);
const PORT = 8089;
// P90 件2：缓存提速开关。默认 0 = 保持 no-store（现状）；设 P87_CACHE=3600 时
// 静态资源与动态注入版发 max-age，浏览器跨 reload 重用，省掉每次整包重下。
// 注意：改了 game.js 注入逻辑后必须重启服务器（脚本内容变了浏览器可能用旧缓存）。
const P87_CACHE = parseInt(process.env.P87_CACHE || '0', 10);
// P99 Q2-1 配对采样：固定随机种子（起局复现）。设 P87_RANDSEED=任意串时，
// 每次 reload 前把 Math.random 替换为同种子 PRNG（mulberry32 式），
// 使斗地主开局发牌/座位/选将轨迹确定 —— 配对采样「reset 两次跑到同一 chooseToUse 状态」的前置。
// 不设则行为不变（引擎原生随机）。固定种子只影响随机序列，不改引擎规则逻辑。
const P87_RANDSEED = process.env.P87_RANDSEED || '';
// 页面级种子覆盖：脚本每局 reset 前写 localStorage.__nn_seed_override 即可换种子，
// 无需重启服务器 —— 每 seed 一局 A(注候选[0]) + 一局 B(注候选[last]) = 一对配对。
const RANDSEED_JS = P87_RANDSEED
  ? `<script type="text/javascript">(function(){
      var seed=null;
      try{ var m=/(?:^|[?&])seed=([^&]*)/.exec(location.search||''); if(m&&m[1]) seed=decodeURIComponent(m[1]); }catch(e){}
      if(!seed){ try{ seed=localStorage.getItem('__nn_seed_override'); }catch(e){} }
      if(!seed) seed='${String(P87_RANDSEED).replace(/[\\'"]/g, '')}';
      var h=2166136261>>>0; for(var i=0;i<seed.length;i++){ h^=seed.charCodeAt(i); h=Math.imul(h,16777619); }
      var a=h>>>0||1;
      function rand(){ a=(a*1664525+1013904223)>>>0; return a/4294967296; }
      Math.random=rand; window.__nnSeed=seed;
    })();</script>`
  : '';
const CACHE_HEAD = P87_CACHE > 0 ? 'public, max-age=' + P87_CACHE : 'no-store';
const MIME = {'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8',
  '.css':'text/css','.json':'application/json','.png':'image/png','.jpg':'image/jpeg',
  '.gif':'image/gif','.svg':'image/svg+xml','.webp':'image/webp','.mp3':'audio/mpeg',
  '.ttf':'font/ttf','.woff':'font/woff','.ogg':'audio/ogg','.mp4':'video/mp4'};
// P91：PRE 服务端内联注入（index.html 响应）—— 每个客户端加载即生效，
// 不依赖 CDP addScriptToEvaluateOnNewDocument 时机（之前 PRE 先于/晚于页面
// 加载导致 banned 未生效、扩展劫持、connect 流程卡死、页面被导航走）。
const PRE_HEAD = `<script type="text/javascript">
window.__dirname='';
window.bannedExtensions=${JSON.stringify(['如真似幻','千幻聆音','十周年UI','祖安武将','全能搜索','手杀全扩','手杀MVP','手杀ui','史诗卡牌','拖拽读取','斗转星移','段位制裁','龙血玄黄','雷霆万钧','末日乱斗','武皇争霸','笨蛋插件','选将美化','更新保护','boss','cardpile','coin','wuxing','identity','SJ Settings','标记补充','皮肤切换','太虚幻境'])};
if(!window.bannedExtensions.contains) window.bannedExtensions.contains=function(x){return this.indexOf(x)>=0;};
// P100：去掉 disable_extension 全禁 —— banned 过滤在非全禁分支内部（L9932-9953），
// 全禁时清单失效。改为仅 banned 劫持类（如真似幻/千幻聆音等），AI优化 等正常加载
// （它是自动选将/auto 的关键依赖）。
// localStorage.setItem('noname_0.9_disable_extension','true');  ← 已移除
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};
window.dcdAnim={loadSpine:function(){return null;},playSpine:function(){return null;},stopSpine:function(){}};
// P96：headless 环境 UI 桩 —— 引擎联机/房间 UI 流程在无 UI 节点时抛错
//（waitForPlayer step0 首行 ui.auto.hide() 等），补缺失对象/方法（仅 headless 兜底，
// 不碰引擎规则逻辑）。load 时注入（engine 已就绪）。
window.addEventListener('load',function(){ try {
  if (typeof ui === 'undefined') return;
  var noop=function(){}; var cl={add:noop,remove:noop,toggle:noop,contains:function(){return false;},addClass:noop,removeClass:noop};
  function mk(o){ o=o||{}; if(typeof o.hide!=='function') o.hide=noop; if(typeof o.show!=='function') o.show=noop; o.classList=o.classList||cl; o.style=o.style||{}; return o; }
  ui.auto=mk(ui.auto); ui.pause=mk(ui.pause); ui.arena=mk(ui.arena);
  // P98：clearArena/联机配置数组依赖（roomlist 与 init 消息反复抛的根因）
  ui.control=ui.control||(typeof document!=='undefined'?document.createElement('div'):null);
  ui.arenalog=ui.arenalog||(typeof document!=='undefined'?document.createElement('div'):null);
  ui.roundmenu=ui.roundmenu||document.createElement('div');
  ui.timer=ui.timer||document.createElement('div');
  ui.autonode=ui.autonode||document.createElement('div');
  if(ui.arena&&!ui.arena.childNodes) ui.arena.childNodes=[];
  ui.playerids=ui.playerids||document.createElement('div');
  ui.cardPileButton=ui.cardPileButton||document.createElement('div');
  try { if (ui.roombase && !ui.roombase.classList) ui.roombase.classList=cl; } catch(e){}
  // 大厅 UI（connectRooms/updaterooms/open-dialog）headless 可省：整体容错
  try { if (ui.create && ui.create.connectRooms && !ui.create.connectRooms._stub) { var _cr=ui.create.connectRooms; ui.create.connectRooms=function(){ try { return _cr.apply(this,arguments); } catch(e){ return null; } }; ui.create.connectRooms._stub=true; } } catch(e){}
  try { if (lib.message.client && lib.message.client.updaterooms && !lib.message.client.updaterooms._stub) { var _ur=lib.message.client.updaterooms; lib.message.client.updaterooms=function(){ try { return _ur.apply(this,arguments); } catch(e){ return null; } }; lib.message.client.updaterooms._stub=true; } } catch(e){}
  try { if (lib.message.client && lib.message.client.updateclients && !lib.message.client.updateclients._stub) { var _uc=lib.message.client.updateclients; lib.message.client.updateclients=function(){ try { return _uc.apply(this,arguments); } catch(e){ return null; } }; lib.message.client.updateclients._stub=true; } } catch(e){}
  if(window.lib){ lib.connectCharacterPack=lib.connectCharacterPack||[]; lib.connectCardPack=lib.connectCardPack||[]; if(lib.config){ lib.config.connect_characters=lib.config.connect_characters||[]; lib.config.connect_cards=lib.config.connect_cards||[]; } }
  // P98：clearArena 整体容错（headless 下 UI 节点级联缺失，逐节点补不收敛）
  try { if (ui.clearArena && !ui.clearArena._stub) { var _ca = ui.clearArena; ui.clearArena = function(n){ try { return _ca.apply(this, arguments); } catch(e){ return null; } }; ui.clearArena._stub = true; } } catch(e){}
  try { if (window.game && game.clearArena && !game.clearArena._stub) { var _ga = game.clearArena; game.clearArena = function(){ try { return _ga.apply(this, arguments); } catch(e){ return null; } }; game.clearArena._stub = true; } } catch(e){}
  ['system','connecting','roomInfo','chat'].forEach(function(k){ try {
    if (ui.create && ui.create[k] && !ui.create[k]._stub) { var orig=ui.create[k]; ui.create[k]=function(){ try { return orig.apply(this,arguments); } catch(e){ return null; } }; ui.create[k]._stub=true; }
  } catch(e){} });
} catch(e){} });
</script>
`;
http.createServer((req,res)=>{
  let u = decodeURIComponent(new URL(req.url,'http://x').pathname);
  if (u === '/') u = '/app.html';
  // P91：index.html 响应内联注入 PRE（先于引擎脚本执行）
  // ?nobot=1：移除 bot.js（其主菜单 90s 死恢复看门狗会周期性 reload 页面，
  //   打断联机 ws 连接/异步流程——联机客户端必须不带 bot.js）
  if (u === '/index.html') {
    const nobot = (req.url.indexOf('nobot') !== -1);
    const fp0 = path.join(ROOT, 'index.html');
    fs.readFile(fp0, (e0, data0) => {
      if (e0) { res.writeHead(500); res.end(); return; }
      let html = data0.toString('utf8');
      const tag = '<script src="game/update.js">';
      if (html.indexOf(PRE_HEAD) === -1 && html.indexOf(tag) !== -1) {
        html = html.replace(tag, (RANDSEED_JS ? RANDSEED_JS + '\n' : '') + PRE_HEAD + '\n' + tag);
      }
      if (nobot) {
        html = html.replace(/<script type="text\/javascript" src="bot\.js"><\/script>/g, '');
        // 双保险：即便残留也抑制 bot.js 自恢复循环（index.html 无 standard head/body 闭合，尾部追加）
        const suppressor = '<script>window.addEventListener("load",function(){var t=setInterval(function(){try{if(window.__NN&&__NN.stop){__NN.stop();}if(localStorage.getItem("__nn_loop")==="1"){localStorage.setItem("__nn_loop","0");}}catch(e){}clearInterval(t)},1500);});</script>';
        html = html + '\n' + suppressor;
      }
      res.writeHead(200, {'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-store'});
      res.end(html);
    });
    return;
  }
  // P89：拦截会抢跳转的扩展页面（如真似幻 rzsh.html 等）——302 回 index。
  if (u.indexOf('/extension/') === 0 && /\/html\/[^/]*\.html$/.test(u)) {
    res.writeHead(302, { 'Location': '/index.html' });
    res.end();
    return;
  }
  // P89：替换 redirect.js——去掉 5s 无条件 setTimeout(loadFailed)。
  // 纯 web（无 cordova）加载 game.js 需 >5s，超时触发 loadFailed
  // → 清 noname_inited → reload 死循环。去掉该定时器让链自然走完。
  if (u === '/app/redirect.js') {
    let rd = fs.readFileSync(path.join(ROOT, 'app/redirect.js'), 'utf8');
    rd = rd.replace("window.cordovaLoadTimeout = setTimeout(loadFailed, 5000);",
                    "/* P89: removed 5s unconditional loadFailed timeout */");
    res.writeHead(200, {'Content-Type':'text/javascript; charset=utf-8', 'Cache-Control': CACHE_HEAD});
    res.end(rd);
    return;
  }
  // P89：game.js 末尾 append 同作用域暴露——必须【内联】在 game.js 同一 script
  // 的顶层作用域内执行（lib/ui/get/_status 是文件级变量，跨 script 或函数作用域
  // 都访问不到）。不改引擎文件，只改服务器返回字节。
  if (u === '/game/game.js') {
    const src = fs.readFileSync(path.join(ROOT, 'game/game.js'), 'utf8');
    // 注入点必须在 `lib.init.init();` 之后、函数闭合 `}` 之前（同一函数作用域，
    // 才能访问 lib/ui/get/_status）。用文本替换而非末尾追加。
    const marker = 'lib.init.init();';
    const idx = src.lastIndexOf(marker);
    if (idx === -1) {
      res.writeHead(500); res.end('marker not found'); return;
    }
    // tail 在 lib.init.init() 之后、函数闭合之前；显式维持 lib.config.dev=true，
    // 防止 loadModeAsync 在模式加载后 delete window.game（web 驱动为此失效）
    const tail = `
try { if (lib && lib.config) lib.config.dev = true; } catch(e) {}
try { window.__nn_lib = lib; window.__nn_game = game; window.__nn_ui = ui;
       window.__nn_get = get; window.__nn_status = _status;
       window.game = game; window.lib = lib; window.ui = ui;
       window.get = get; window._status = _status; } catch(e) { window.__nn_exposeErr = String(e && e.message || e); }
`;
    const patched = src.slice(0, idx + marker.length) + tail +
                    src.slice(idx + marker.length);
    res.writeHead(200, {'Content-Type':'text/javascript; charset=utf-8', 'Cache-Control': CACHE_HEAD});
    res.end(patched);
    return;
  }
  const fp = path.normalize(path.join(ROOT, u));
  if (fp.toLowerCase().indexOf(ROOT.toLowerCase()) !== 0) { res.writeHead(403); res.end('forbidden'); return; }
  fs.stat(fp,(err,st)=>{
    if (err || !st.isFile()) { res.writeHead(404); res.end('nf '+u); return; }
    fs.readFile(fp,(e,data)=>{
      if (e) { res.writeHead(500); res.end(); return; }
      res.writeHead(200, {'Content-Type': MIME[path.extname(fp).toLowerCase()]||'application/octet-stream','Cache-Control': CACHE_HEAD});
      res.end(data);
    });
  });
}).listen(PORT, ()=>console.log('p87 static on', PORT, ROOT));
