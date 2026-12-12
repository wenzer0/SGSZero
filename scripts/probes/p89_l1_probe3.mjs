// P89 L1 探测3：reload 后 config.json 内容 + lib.config.mode 实际值 + 尝试 loadModeAsync 复位
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push(m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,150)); });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression, aw=false) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: aw }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname = ${JSON.stringify((process.env.NONAME_APP || ''))};
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('noname_0.9_directstart','true');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(8000);

console.log('cfg:', await evl(`(() => { try { const c = JSON.parse(localStorage.getItem('noname_0.9_config')||'{}'); return JSON.stringify({mode: c.mode, keys: Object.keys(c).filter(k=>/mode|direct|splash/.test(k)).slice(0,10)}); } catch(e){ return 'ERR '+e.message; } })()`));
console.log('game-mode:', await evl(`(() => { const g=window.game; let m=null; try{ m = (function(){ return typeof lib!=='undefined' ? lib.config.mode : 'no-lib'; })(); }catch(e){ m='ERR'; } return JSON.stringify({mode: m, hasLoadModeAsync: typeof g.loadModeAsync, hasSwitchMode: typeof g.switchMode}); })()`));
ws.close();