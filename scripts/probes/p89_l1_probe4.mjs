// P89 L1 探测4：两次加载流程——先初始化写 config，再 directstart 自动开局
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,180)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,220)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)};
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });

// 第一遍：初始化到主菜单（写 config）
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);
console.log('pass1:', await evl(`JSON.stringify({players:window.game&&game.players?game.players.length:-1, cfg:localStorage.getItem('noname_0.9_config')?JSON.parse(localStorage.getItem('noname_0.9_config')).mode||'(no-mode)':'(no-cfg)', body:(document.body.innerText||'').slice(0,40)})`));

// 第二遍：设 directstart + mode，reload
console.log('set direct:', await evl(`(() => { try { window.game.saveConfig('mode','doudizhu'); } catch(e){} localStorage.setItem('noname_0.9_directstart','true'); localStorage.setItem('noname_0.9_mode','doudizhu'); return 'done'; })()`));
console.log('cfg after save:', await evl(`(() => { try { return JSON.parse(localStorage.getItem('noname_0.9_config')||'{}').mode || '(none)'; } catch(e){ return 'ERR'; } })()`));
await send('Page.reload', { ignoreCache: true });
await sleep(10000);
for (let i = 0; i < 60; i++) {
  await sleep(2000);
  const s = await evl(`JSON.stringify({players:window.game&&game.players?game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`);
  let o = {}; try { o = JSON.parse(s); } catch(e){}
  if (o.players > 0) { console.log('[OPEN at', i*2+'s]', s); break; }
  if (i % 5 === 0) console.log('[t='+i*2+'s]', s);
}
console.log('\n=== console ==='); for (const l of logs.slice(-25)) console.log(l);
ws.close();