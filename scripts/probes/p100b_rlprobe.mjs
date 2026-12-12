// P100 件3：单座位 gym（me 座位，23 步完整局机制实证）RL 探针
// 对抗规则对手（引擎内置 AI），非 self-play 非模仿。测动作级方向性三分。
import { createGym } from './p90_gym.mjs';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const RESULTS = [];
const STRAT = (process.argv[2] === 'B') ? 'B' : 'A';  // A=非取消第一, B=随机
const N = parseInt(process.argv[3] || '3', 10);

async function runOne(gym, strat, idx) {
  const obs = await gym.reset();
  const meName = obs.name;
  let steps = 0, reward = null;
  for (let k = 0; k < 300; k++) {
    const acts = await gym.legalActions();
    if (!acts.length) { const d = await gym.getDecision(); if (d && d.over) break; await sleep(800); continue; }
    const pick = (strat === 'A')
      ? (acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0])
      : acts[Math.floor(Math.random() * acts.length)];
    const r = await gym.step(pick.id);
    steps++;
    if (r.done) { reward = r.reward; break; }
  }
  return { me: meName, strat, steps, reward, done: reward !== null };
}

const gym = await createGym({ cdpPort: 9222, pageUrl: 'http://127.0.0.1:8089/index.html', logTo: 'p100b_rlprobe.log', autoAssertHidden: false });
try {
  for (let i = 0; i < N; i++) {
    const r = await runOne(gym, STRAT, i);
    RESULTS.push(r);
    console.log(`[probe-${STRAT}#${i}] me=${r.me} steps=${r.steps} done=${r.done} reward=${r.reward}`);
    if (i < N - 1) { console.log('--- 开新局 ---'); }
  }
  const doneGames = RESULTS.filter(r => r.done && r.reward !== null);
  const wins = doneGames.filter(r => r.reward === 1).length;
  const losses = doneGames.filter(r => r.reward === -1).length;
  console.log('=== 三分读数（STRAT=' + STRAT + ', N=' + N + '）===');
  console.log('样本量 done=' + doneGames.length + '/' + N);
  console.log('return: win=' + wins + ' loss=' + losses + ' (+1胜/-1负, 0=未终局)');
  console.log('可用信号率(非tie/终局占比): ' + (N ? (doneGames.length / N).toFixed(2) : 'n/a'));
  console.log('方向一致性(胜率 vs 50%): ' + (doneGames.length ? (wins / doneGames.length).toFixed(2) : 'n/a'));
} catch (e) {
  console.log('[probe ERROR]', e.message);
} finally {
  await gym.close();
}
