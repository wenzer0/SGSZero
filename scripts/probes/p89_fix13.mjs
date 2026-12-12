// P89 fix13：__dirname='' 保住 configprefix=noname_0.9_，验证 disable_extension/mode 生效
const sleep = ms => new Promise(r => setTimeout(r, ms));
const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) { console.log('NO PAGE'); process.exit(1); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0; const pending = new Map(); const logs = [];
ws.addEventListener('message', ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; } if (m.method === 'Runtime.consoleAPICalled') logs.push('['+m.params.type+'] ' + m.params.args.map(a=>a.value??a.description??'').join(' ').slice(0,180)); });
await new Promise((res, rej) => { ws.addEventListener('open', res); ws.addEventListener('error', rej); setTimeout(rej, 5000); });
const send = (method, params={}) => new Promise(res => { const i=++id; pending.set(i,res); ws.send(JSON.stringify({id:i,method,params})); });
const evl = async (expression) => { const r = await send('Runtime.evaluate', { expression, returnByValue: true }); if (r.result && r.result.exceptionDetails) return 'EXC:' + (r.result.exceptionDetails.exception && r.result.exceptionDetails.exception.description || r.result.exceptionDetails.text || '').slice(0,250); return r.result && r.result.result ? r.result.result.value : 'null'; };
await send('Runtime.enable'); await send('Page.enable');

const PRE = `window.__dirname = '';
localStorage.setItem('noname_inited','nodejs');
localStorage.setItem('noname_0.9_disable_extension','true');
localStorage.setItem('exchangever','5.5');
sessionStorage.setItem('no_bilibili','1');
window.alert=function(){}; window.confirm=function(){return true;};`;
await send('Page.addScriptToEvaluateOnNewDocument', { source: PRE });
await send('Page.navigate', { url: 'http://127.0.0.1:8089/index.html' });
await sleep(12000);

console.log(JSON.stringify({
  prefix: await evl(`(() => { try { return (typeof lib!=='undefined'&&lib.configprefix)|| (window.__nn_lib&&__nn_lib.configprefix) || '?'; } catch(e){ return 'ERR'; } })()`),
  expose: await evl(`typeof window.__nn_lib`),
  cfgDisable: await evl(`localStorage.getItem('noname_0.9_disable_extension')`),
  cfgMode: await evl(`(() => { try { return JSON.parse(localStorage.getItem('noname_0.9_config')||'{}').mode||'(none)'; } catch(e){ return 'ERR'; } })()`),
  body: await evl(`(document.body.innerText||'').slice(0,50)`)
}));
console.log('console-exts:', logs.filter(x=>/extension|Error|uncaught/i.test(x)).slice(-8).join(' | ') || '(none)');
ws.close();
