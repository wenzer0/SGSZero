import fs from 'node:fs';
import { LSTMNet } from './p112_lstm.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const keys = ['emb','Wx','Wh','b','Wx2','Wh2','b2','W1','b1','W2','b2m','W3','b3'];
for (;;) {
  try {
    const list = [];
    for (let i = 1; i <= 9; i++) {
      try { const j = JSON.parse(fs.readFileSync(`p112_w_i${i}.json`,'utf8')); if (j.p) list.push({ p: j.p, games: j.games, i }); } catch(e){}
    }
    if (list.length) {
      const base = list[0].p;
      const avg = {};
      for (const k of keys) {
        const arr0 = base[k]; const out = new Array(arr0.length).fill(0);
        for (const x of list) { const a = x.p[k]; for (let i = 0; i < out.length; i++) out[i] += a[i] / list.length; }
        avg[k] = out;
      }
      fs.writeFileSync('p112_shared.json', JSON.stringify({ p: avg, by: list.map(x=>x.i), games: list.reduce((a,b)=>a+(b.games||0),0), at: Date.now() }));
    }
  } catch(e) {}
  await sleep(25000);
}
