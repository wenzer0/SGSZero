// 每 20s 聚合 9 实例本地 w → p111_shared_w.json
import fs from 'node:fs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
for (;;) {
  try {
    const ws = [];
    for (let i = 1; i <= 9; i++) {
      try {
        const j = JSON.parse(fs.readFileSync(`p111_w_i${i}.json`, 'utf8'));
        if (Array.isArray(j.w)) ws.push({ w: j.w, by: i, games: j.games });
      } catch(e) {}
    }
    if (ws.length) {
      const avg = new Array(7).fill(0);
      for (const x of ws) for (let d = 0; d < 7; d++) avg[d] += x.w[d] / ws.length;
      fs.writeFileSync('p111_shared_w.json', JSON.stringify({ w: avg.map(x => Math.round(x*10000)/10000), by: ws.map(x=>x.by), games: ws.reduce((a,b)=>a+(b.games||0),0), at: Date.now() }));
    }
  } catch(e) {}
  await sleep(20000);
}
