// 裴秀「行图 / 爵制」求解核心
// 规则（移动版·修改版）：
//   行图（锁定技）：使用牌结算后记录此牌点数 r。
//     · 使用牌时，若 此牌点数 d 整除 r（d 是 r 的约数）→ 摸一张牌
//     · 若已有记录 r，使用点数为 r 的倍数（r 整除 d）的牌 → 无次数限制
//   爵制：出牌阶段，可弃置 >=2 张牌，从牌堆随机获得一张点数为 x 的牌，
//         x = 弃牌点数之和 mod 13，余 0 则取 13。可无限次发动，不改变行图记录。

export const POINT_NAMES = ['', 'A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];

export const pointLabel = p => POINT_NAMES[p] || String(p);

export const divisorsOf = r => {
  const out = [];
  for (let d = 1; d <= 13; d++) if (r % d === 0) out.push(d);
  return out;
};

export const multiplesOf = r => {
  const out = [];
  for (let d = r; d <= 13; d += r) out.push(d);
  return out;
};

// ---------------------------------------------------------------- 行图链求解
/**
 * @param cards  [{point:1..13, isKill:bool, name:string, excluded:bool}]
 * @param r0     当前「行图」已记录的点数；0 表示本回合尚未记录
 * @param opts   {draw, freeKill, play, crossbow}  权重 / 是否有连弩
 * @returns {score, path:[{point,isKill,draw,free,drawTotal,killTotal}], draws, freeKills, kills}
 */
export function solveChain(cards, r0, opts = {}) {
  const w = { draw: 100, freeKill: 10, play: 0, ...opts };
  const crossbow = !!w.crossbow;

  // 按 (点数, 是否杀) 分桶，减少状态数
  const bucketMap = new Map();
  for (const c of cards) {
    if (c.excluded) continue;
    const k = c.point * 2 + (c.isKill ? 1 : 0);
    if (!bucketMap.has(k)) bucketMap.set(k, { point: c.point, isKill: !!c.isKill, count: 0 });
    bucketMap.get(k).count++;
  }
  const buckets = [...bucketMap.values()];
  const n = buckets.length;
  if (!n) return { score: 0, path: [], draws: 0, freeKills: 0, kills: 0 };

  const counts = buckets.map(b => b.count);
  const memo = new Map();

  // 返回 {score, choice, draw, free}
  function rec(r, quotaUsed) {
    const key = counts.join(',') + '|' + r + '|' + (quotaUsed ? 1 : 0);
    const hit = memo.get(key);
    if (hit) return hit;

    let best = { score: 0, choice: -1, draw: 0, free: false };
    for (let i = 0; i < n; i++) {
      if (counts[i] <= 0) continue;
      const b = buckets[i];
      const d = b.point;
      const draw = r > 0 && r % d === 0;
      const free = r > 0 && d % r === 0;

      let q = quotaUsed;
      if (b.isKill && !free && !crossbow) {
        if (q) continue;          // 本回合的【杀】次数已用尽
        q = true;
      }

      counts[i]--;
      const sub = rec(d, q);
      counts[i]++;

      const sc =
        sub.score +
        (draw ? w.draw : 0) +
        (b.isKill && free ? w.freeKill : 0) +
        w.play;

      if (sc > best.score) best = { score: sc, choice: i, draw, free };
    }
    memo.set(key, best);
    return best;
  }

  rec(r0, false);
  const root = memo.get(counts.join(',') + '|' + r0 + '|0') || { score: 0 };

  // 沿 memo 回溯出路径
  const path = [];
  let r = r0, quota = false;
  while (true) {
    const st = memo.get(counts.join(',') + '|' + r + '|' + (quota ? 1 : 0));
    if (!st || st.choice < 0) break;
    const b = buckets[st.choice];
    if (b.isKill && !st.free && !crossbow) quota = true;
    counts[st.choice]--;
    path.push({ point: b.point, isKill: b.isKill, draw: st.draw, free: st.free });
    r = b.point;
  }

  let d = 0, f = 0, k = 0;
  for (const s of path) {
    if (s.draw) d++;
    if (s.isKill) { k++; if (s.free) f++; }
    s.drawTotal = d; s.freeTotal = f;
  }

  return { score: root.score, path, draws: d, freeKills: f, kills: k };
}

// ---------------------------------------------------------------- 爵制 弃牌表
/**
 * 枚举「弃置 >=2 张牌 → 获得点数 x」的所有可行 x，并给出代价最小的弃牌组合。
 * @param cards 全部手牌（含被行图链保留的牌）
 * @param costOf (card) => number，弃掉它的“心疼程度”
 * @returns Map<targetPoint(1..13), {cards:[...], count, cost, sum}>
 */
export function jueZhiTable(cards, costOf) {
  const items = cards.map((c, i) => ({ ...c, idx: i, cost: costOf ? costOf(c) : 1 }));
  const INF = Infinity;
  // dp[residue][min(count,2)] = min cost
  const dp = Array.from({ length: 13 }, () => [INF, INF, INF]);
  const par = Array.from({ length: items.length + 1 }, () =>
    Array.from({ length: 13 }, () => [null, null, null])
  );
  dp[0][0] = 0;

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const nd = dp.map(row => row.slice());
    const np = par[i + 1];
    for (let res = 0; res < 13; res++) {
      for (let k = 0; k < 3; k++) {
        if (dp[res][k] === INF) continue;
        const nr = (res + it.point) % 13;
        const nk = Math.min(k + 1, 2);
        const nc = dp[res][k] + it.cost;
        if (nc < nd[nr][nk]) {
          nd[nr][nk] = nc;
          np[nr][nk] = { from: [res, k], item: i };
        }
      }
    }
    for (let res = 0; res < 13; res++) for (let k = 0; k < 3; k++) dp[res][k] = nd[res][k];
  }

  const out = new Map();
  for (let res = 0; res < 13; res++) {
    const cost = dp[res][2];
    if (cost === INF) continue;
    const target = res === 0 ? 13 : res;
    // 回溯
    const picked = [];
    let cur = [res, 2];
    for (let i = items.length; i > 0; i--) {
      const p = par[i][cur[0]][cur[1]];
      if (p && p.item === i - 1) {
        picked.push(items[p.item]);
        cur = p.from;
      }
    }
    if (picked.length < 2) continue;
    const sum = picked.reduce((a, c) => a + c.point, 0);
    out.set(target, { cards: picked, count: picked.length, cost, sum });
  }
  return out;
}

// ---------------------------------------------------------------- 爵制 建议
/**
 * 对每个可获得的点数，模拟「弃掉这些牌 + 得到一张该点数的牌」后重算行图链，
 * 返回按收益排序的建议。爵制不改变行图记录，所以只重算手牌。
 */
export function jueZhiAdvice(cards, r0, opts = {}) {
  const base = solveChain(cards, r0, opts);
  const allowDefense = !!opts.allowDefenseDiscard;

  // 每张牌对最优链的边际贡献：抽掉它，最优链会掉多少分
  const marginal = cards.map((_, i) => {
    const without = cards.filter((__, j) => j !== i);
    return base.score - solveChain(without, r0, opts).score;
  });

  // 默认把桃/闪/无懈和被玩家标记保留的牌视为「不可弃」
  const costOf = c => {
    if (c.excluded) return Infinity;
    if (c.defense && !allowDefense) return Infinity;
    const m = c.idx >= 0 ? marginal[c.idx] : 0;
    return 1 + m * 10;
  };

  let table = jueZhiTable(cards, costOf);
  let relaxed = false;
  if (!table.size) {
    // 全手牌都是防守牌：放开限制再算一次
    relaxed = true;
    table = jueZhiTable(cards, c => (c.excluded ? Infinity : 1 + (c.idx >= 0 ? marginal[c.idx] : 0) * 10));
  }

  const out = [];
  for (const [target, v] of table) {
    const killed = new Set(v.cards.map(c => c.idx));
    const rest = cards.filter((_, i) => !killed.has(i));
    rest.push({ point: target, name: '爵制所得', isKill: false, defense: false, excluded: false });
    const after = solveChain(rest, r0, opts);
    out.push({
      target,
      discard: v.cards,
      sum: v.sum,
      cost: v.cost,
      usesDefense: v.cards.some(c => c.defense),
      draws: after.draws,
      kills: after.kills,
      freeKills: after.freeKills,
      dDraw: after.draws - base.draws,
      dKill: after.kills - base.kills,
      dScore: after.score - base.score,
      chain: after,
    });
  }
  out.sort((a, b) => (b.dScore - a.dScore) || (a.cost - b.cost));
  return { base, advice: out, relaxed };
}

// ---------------------------------------------------------------- 输入解析
export function parseHand(text) {
  const tokens = text.split(/[\s,，、;；]+/).filter(Boolean);
  const cards = [];
  for (const tk of tokens) {
    let t = tk.replace(/[【】\[\]()]/g, '');
    let point = 0;
    let name = '';

    // 末尾是 A/J/Q/K 或数字
    const mEnd = t.match(/^(.*?)(10|[1-9]|[AJQK])$/i);
    if (mEnd) {
      const tail = mEnd[2].toUpperCase();
      point = tail === 'A' ? 1 : tail === 'J' ? 11 : tail === 'Q' ? 12 : tail === 'K' ? 13 : Number(tail);
      name = mEnd[1];
    } else {
      const mStart = t.match(/^(10|[1-9]|[AJQK])(.*)$/i);
      if (mStart) {
        const head = mStart[1].toUpperCase();
        point = head === 'A' ? 1 : head === 'J' ? 11 : head === 'Q' ? 12 : head === 'K' ? 13 : Number(head);
        name = mStart[2];
      }
    }
    if (point < 1 || point > 13) continue;
    name = name.replace(/[（(].*?[)）]/g, '').trim();
    cards.push({
      point,
      name: name || '未知牌',
      isKill: /杀/.test(name),
      defense: /桃|闪|无懈/.test(name),
      excluded: false,
    });
  }
  return cards;
}

export function formatChain(res, r0) {
  const lines = [];
  lines.push(`起点：行图记录 = ${r0 ? pointLabel(r0) : '无（首张牌不触发任何效果）'}`);
  res.path.forEach((s, i) => {
    const tags = [];
    if (s.draw) tags.push('摸1张');
    if (s.free) tags.push('无次数限制');
    lines.push(
      `${String(i + 1).padStart(2, ' ')}. 出【${pointLabel(s.point)}】${s.isKill ? '（杀）' : ''}  ${tags.length ? '→ ' + tags.join(' + ') : '→ —'}`
    );
  });
  lines.push(`合计：摸 ${res.draws} 张，可出杀 ${res.kills} 张（其中 ${res.freeKills} 张无次数限制）`);
  return lines.join('\n');
}
