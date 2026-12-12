import fs from 'node:fs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
for (;;) {
  try {
    const list = [];
    for (let i = 1; i <= 9; i++) { try { const j = JSON.parse(fs.readFileSync(`p114_w_i${i}.json`,'utf8')); if (Array.isArray(j.w)) list.push(j); } catch(e){} }
    if (list.length) {
      const avg = new Array(7).fill(0);
      for (const x of list) for (let d = 0; d < 7; d++) avg[d] += x.w[d] / list.length;
      fs.writeFileSync('p114_shared_w.json', JSON.stringify({ w: avg.map(x=>Math.round(x*10000)/10000), by: list.length, games: list.reduce((a,b)=>a+(b.games||0),0), at: Date.now() }));
    }
  } catch(e) {}
  await sleep(15000);
}
