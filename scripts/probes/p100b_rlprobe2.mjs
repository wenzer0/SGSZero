// P100 件2：逐步 r.info 诊断（injected/fallback/reason/nextType + ev.name + done），STRAT=A N=3
import fs from 'node:fs';
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const STRAT = process.argv[2] || 'A';
const N = parseInt(process.argv[3] || '3', 10);
const STEPLOG = 'p100b_rlprobe2.step.log';
const rec = l => { try { fs.appendFileSync(STEPLOG, l + '\n'); } catch(e){} console.log(l); };
const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100b_rlprobe2.log', autoAssertHidden: false });
let summary = [];

async function runOne(idx) {
  const obs = await gym.reset();
  rec(`[game#${idx}] me=${obs.name} others=${JSON.stringify(obs.others.map(o => o && o.name))}`);
  let steps = 0, reward = null, doneF = false;
  for (let k = 0; k < 300; k++) {
    const d = await gym.getDecision();
    const evn = d ? (d.evName || (d.pending ? 'pending' : d.reason)) : '?';
    const acts = await gym.legalActions();
    if (!acts.length) {
      if (d && d.over) { rec(`[game#${idx} step${k}] EV=over -> DONE(over)`); doneF = true; break; }
      rec(`[game#${idx} step${k}] ev=${evn} no-actions (pending=${d ? d.pending : '?'}) wait`);
      await sleep(700); continue;
    }
    const pick = (STRAT === 'A')
      ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0])
      : acts[Math.floor(Math.random() * acts.length)];
    const r = await gym.step(pick.id);
    const info = r.info || {};
    steps++;
    const line = `[game#${idx} step${steps}] ev=${evn} pick=${pick.kind}:${String(pick.desc).slice(0, 14)} injected=${info.injected || '-'} fb=${info.fallback || '-'} reason=${info.reason || '-'} next=${info.nextType || '-'} done=${r.done} reward=${r.reward}`;
    rec(line);
    if (r.done) { reward = r.reward; doneF = true; rec(`[game#${idx} step${steps}] GAME DONE reward=${r.reward} victory=${r.info && r.info.victory}`); break; }
    // 载入失败/异常高亮
    if (info.fallback || (info.reason && info.reason !== 'over')) rec(`  >> fallback=${info.fallback} reason=${info.reason}`);
  }
  summary.push({ idx, steps, done: doneF, reward });
  rec(`[game#${idx} RESULT] steps=${steps} done=${doneF} reward=${reward}`);
}
try {
  for (let i = 0; i < N; i++) await runOne(i);
  const dn = summary.filter(s => s.done);
  rec('=== P100件2 判定材料 ===');
  summary.forEach(s => rec(JSON.stringify(s)));
  rec('done样本=' + dn.length + '/' + N);
  rec('可用信号率=' + (N ? (dn.length / N).toFixed(2) : 'n/a'));
  if (dn.length) rec('方向一致性(胜/终局)=' + (dn.filter(s => s.reward === 1).length / dn.length).toFixed(2));
} catch (e) {
  rec('[probe ERROR] ' + e.message);
} finally {
  await gym.close();
}
