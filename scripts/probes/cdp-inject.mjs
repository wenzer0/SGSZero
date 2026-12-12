// 往正在运行的游戏页面里当场注入 bot.js，并抓取控制台输出
// 用法：node bot/cdp-inject.mjs

const sleep = ms => new Promise(r => setTimeout(r, ms));

const list = await (await fetch('http://127.0.0.1:9222/json')).json();
const page = list.find(t => t.type === 'page');
if (!page) {
	console.log('没有找到游戏页面');
	process.exit(0);
}

const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
const logs = [];

ws.addEventListener('message', ev => {
	const m = JSON.parse(ev.data);
	if (m.id && pending.has(m.id)) {
		pending.get(m.id)(m);
		pending.delete(m.id);
		return;
	}
	if (m.method === 'Runtime.consoleAPICalled') {
		const txt = (m.params.args || []).map(a => a.value ?? a.description ?? '').join(' ');
		logs.push(`[${m.params.type}] ${txt}`);
	}
	if (m.method === 'Runtime.exceptionThrown') {
		const d = m.params.exceptionDetails;
		logs.push(`[异常] ${d.text} ${(d.exception && d.exception.description) || ''}`);
	}
});

await new Promise((res, rej) => {
	ws.addEventListener('open', res);
	ws.addEventListener('error', rej);
	setTimeout(rej, 5000);
});

const send = (method, params = {}) =>
	new Promise(res => {
		const i = ++id;
		pending.set(i, res);
		ws.send(JSON.stringify({ id: i, method, params }));
	});

await send('Runtime.enable');
await send('Log.enable');

// 1) 注入
const inj = await send('Runtime.evaluate', {
	expression: `(function(){
		var old = document.getElementById('__nn_script');
		if (old) old.remove();
		var s = document.createElement('script');
		s.id = '__nn_script';
		s.src = 'bot.js?t=' + Date.now();
		document.body.appendChild(s);
		return '已插入 script 标签';
	})()`,
	returnByValue: true,
});
console.log('注入：', inj.result?.result?.value);

await sleep(3000);

// 2) 查状态
const EXPR = `(() => {
	const g = window.game, l = window.lib;
	const h = document.getElementById('__nn_hud');
	return JSON.stringify({
		title: document.title,
		url: location.pathname.split('/').pop(),
		hud: h ? h.textContent.replace(/\\n/g, ' | ') : null,
		bot: typeof window.__NN,
		game: typeof g,
		players: (g && g.players) ? g.players.length : -1,
		auto: (window._status || {}).auto
	}, null, 1);
})()`;

const st = await send('Runtime.evaluate', { expression: EXPR, returnByValue: true });
console.log('\n=== 当前状态 ===');
console.log(st.result?.result?.value || JSON.stringify(st));

console.log('\n=== 控制台输出（最近 20 条）===');
console.log(logs.slice(-20).join('\n') || '(无)');

ws.close();
