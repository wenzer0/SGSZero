// p90_gym_demo.mjs —— 真实引擎 gym 样例：reset → step×k → done
// 策略：随机策略（80% 非取消 + 20% 取消）；reward 为「最小闭环信号」（终局±1，非训练信号）
import { createGym } from './p90_gym.mjs';

const gym = await createGym({ logTo: 'p90_gym_run.log', autoAssertHidden: true });
const steps = [];

try {
  console.log('=== reset ===');
  const obs = await gym.reset();
  console.log('obs keys:', Object.keys(obs).join(','));
  console.log('me:', obs.name, 'identity:', obs.identity, 'hp:', obs.hp + '/' + obs.maxHp,
    'hand:', obs.hand.map(h => h.name + h.suit).join(' '), 'deck:', obs.deck);
  console.log('others:', obs.others.map(o => o.name + '(' + o.handCount + '张,' + (o.identity || '?') + ')').join(' '));
  const a1 = obs._noHidden;
  console.log('assertNoHidden(自动挂载):', a1 && a1.ok ? 'PASS' : 'FAIL', (a1 && a1.errs || []).slice(0, 5));

  for (let k = 0; k < 40; k++) {
    const acts = await gym.legalActions();
    if (!acts.length) {
      const d = obs.decision;
      console.log('no actions at step', k, 'decision=', JSON.stringify(d));
      break;
    }
    // 策略：随机选非取消候选的 80%，其余 20% 选取消（撞 cancel 路径），覆盖多种决策类型
    const nonCancel = acts.filter(a => String(a.desc).indexOf('[取消]') !== 0);
    const cancels = acts.filter(a => String(a.desc).indexOf('[取消]') === 0);
    let pick;
    if (Math.random() < 0.8 && nonCancel.length) pick = nonCancel[Math.floor(Math.random() * nonCancel.length)];
    else if (cancels.length) pick = cancels[0];
    else pick = acts[0];
    const r = await gym.step(pick.id);
    steps.push({ k, type: pick.kind, desc: pick.desc, reward: r.reward, done: r.done, info: r.info });
    const ev = r.obs && r.obs.decision ? r.obs.decision.evName || r.obs.decision.reason : '?';
    console.log(`step ${k}: [${pick.kind}] ${pick.desc} → reward=${r.reward} done=${r.done} ev=${ev} info=${JSON.stringify(r.info).slice(0, 80)}`);
    if (r.done) { console.log('=== GAME OVER === reward=' + r.reward + ' victory=' + (r.info && r.info.victory)); break; }
  }
} catch (e) {
  console.log('[demo ERROR]', e.message);
} finally {
  await gym.close();
}
console.log('decisions made:', steps.length);
console.log('[demo-result] done, see p90_gym_run.log for pump trace');