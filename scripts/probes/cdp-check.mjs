// 连上游戏的调试端口，直接查看页面内部状态
// 用法：node bot/cdp-check.mjs

const list = await (await fetch('http://127.0.0.1:9222/json')).json();

console.log('=== 打开的页面 ===');
for (const t of list) {
	console.log(`  [${t.type}] ${t.title}`);
	console.log(`        ${t.url}`);
}

const pages = list.filter(t => t.type === 'page');
if (!pages.length) {
	console.log('\n没有找到页面');
	process.exit(0);
}

const EXPR = `(() => {
	const g = window.game, l = window.lib;
	return JSON.stringify({
		title: document.title,
		url: location.href,
		readyState: document.readyState,
		bodyKids: document.body ? document.body.children.length : -1,
		hud: !!document.getElementById('__nn_hud'),
		bot: typeof window.__NN,
		game: typeof g,
		lib: typeof l,
		status: typeof window._status,
		players: (g && g.players) ? g.players.length : -1,
		phase: (g && g.phaseNumber) || null,
		bodyHead: document.body ? document.body.innerHTML.slice(0, 180) : ''
	}, null, 1);
})()`;

for (const page of pages) {
	console.log(`\n=== 页面：${page.title} ===`);
	try {
		const ws = new WebSocket(page.webSocketDebuggerUrl);
		let id = 0;
		const pending = new Map();

		ws.addEventListener('message', ev => {
			const m = JSON.parse(ev.data);
			if (m.id && pending.has(m.id)) {
				pending.get(m.id)(m);
				pending.delete(m.id);
			}
		});

		await new Promise((res, rej) => {
			ws.addEventListener('open', res);
			ws.addEventListener('error', rej);
			setTimeout(rej, 4000);
		});

		const send = (method, params = {}) =>
			new Promise(res => {
				const i = ++id;
				pending.set(i, res);
				ws.send(JSON.stringify({ id: i, method, params }));
			});

		const r = await send('Runtime.evaluate', { expression: EXPR, returnByValue: true });
		const val = r.result && r.result.result && r.result.result.value;
		console.log(val || JSON.stringify(r, null, 1));

		ws.close();
	} catch (e) {
		console.log('连不上：' + e.message);
	}
}
