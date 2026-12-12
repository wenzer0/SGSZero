// p90_gym_opp_demo.mjs —— oppDesc 携带合法动作列表验证：holdSeat 全局接管对手座位
// 流程：reset({holdSeat: 农民A}) → 对局伊始 patch 事件 isMine → 该座位整个对局挂起
// → 每次决策经 opponentPolicy.decide（d.actions = 该座位合法候选列表）注入 → playUntilOver
// 到终局。验证：oppCalls>0（决策真被外部策略接管）、类型统计、终局 done/victory 返回。
import { createGym } from './p90_gym.mjs';

let oppCalls = 0; const oppTypeCount = {};
const opponentPolicy = {
  decide: async (d) => {
    oppCalls++;
    const t = d.nm || '?';
    oppTypeCount[t] = (oppTypeCount[t] || 0) + 1;
    const acts = d.actions || [];
    if (!acts.length) { console.log(`[opp#${oppCalls}] ${t} (${d.p}) 候选空 → engine`); return 'engine'; }
    const pick = acts.find(a => String(a.desc).indexOf('[取消]') !== 0) || acts[0];
    if (oppCalls <= 6) console.log(`[opp#${oppCalls}] ${t} (${d.p}) 候选 ${acts.length} 个 → [${pick.kind}] ${String(pick.desc).slice(0, 22)}`);
    return { id: pick.id };
  },
};

const gym = await createGym({ logTo: 'p90_gym_opp.log', opponentPolicy, autoAssertHidden: true, holdSeat: 1 });
try {
  const obs = await gym.reset();
  console.log('=== reset ===');
  console.log('me:', obs.name, obs.identity, 'hp:', obs.hp + '/' + obs.maxHp, 'deck:', obs.deck);
  console.log('others:', obs.others.map(o => o.name + '(' + o.handCount + '张)').join(' '));
  console.log('断言:', obs._noHidden.ok);
  const take = obs.others[0];
  if (!take) { console.log('no others'); await gym.close(); process.exit(0); }
  console.log('holdSeat 接管（index 1）:', obs.others[0] ? obs.others[0].name : '?', '—— 整局由 opponentPolicy 代打该座位');
  const fin = await gym.playUntilOver(300000);
  console.log('=== 接管席打完 === done=' + fin.done + ' victory=' + fin.victory + ' reason=' + (fin.reason || '-') + ' ===');
  console.log('opponent decide 调用统计:', JSON.stringify(oppTypeCount));
} catch (e) {
  console.log('[opp-demo ERROR]', e.message);
} finally {
  await gym.close();
}
console.log('[opp-demo-result] oppCalls=' + oppCalls);