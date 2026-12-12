// P89 修复迭代11：验证 game.js 尾部暴露 __nn_lib/ui/get/status 生效
const APP = process.env.NONAME_APP; if (!APP) { console.error('[probe] 请设置环境变量 NONAME_APP 指向无名杀的 resources/app 目录'); process.exit(1); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,180)); if (m.method === 'Runtime.exceptionThrown') { const d=m.params.exceptionDetails; logs.push('[EXC] '+(d.exception&&d.exception.description||d.text||'').slice(0,200)); } });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname = ${JSON.stringify(APP)};
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(10000);

console.log('expose:', await evl(`JSON.stringify({lib:typeof window.__nn_lib, game:typeof window.__nn_game, ui:typeof window.__nn_ui, status:typeof window.__nn_status, expRet: (typeof window.__nn_lib==='object')})`));
console.log('lib mode:', await evl(`(() => { try { const l=window.__nn_lib; return JSON.stringify({mode: l&&l.config?l.config.mode:'?', allMode: l&&l.config&&l.config.all?l.config.all.mode.slice(0,8):[], speed: l&&l.config?l.config.game_speed:'?'}); } catch(e){ return 'ERR '+e.message; } })()`));
console.log('players:', await evl(`JSON.stringify({players:window.__nn_game&&window.__nn_game.players?window.__nn_game.players.length:-1, body:(document.body.innerText||'').slice(0,60)})`));
console.log('\n=== console ==='); for (const l of logs.slice(-18)) console.log(l);
ws.close();