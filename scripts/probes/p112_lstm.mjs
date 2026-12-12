// p112_lstm.mjs —— 真引擎强表示：手牌 tag 序列 + 历史出牌 LSTM + 7 维 φ → MLP
// 纯 JS 实现（前向 + 截断 BPTT；末隐状态参与预测，梯度反传一步 LSTM 单元）
// 供 p112_train.mjs（9 实例并行在线训练）与评估臂共用。
const EMB = 16, H = 32, MLP = 128;

// ---------- token 化 ----------
export function makeVocab() {
  // 牌名 + 数字 → 稳定 id；上下文 token 单独编号
  const v = new Map();
  let id = 0;
  v.set('[PAD]', id++);
  v.set('[UNK]', id++);
  const names = ['sha', 'shan', 'tao', 'jiu', 'wuxie', 'juedou', 'nanman', 'wanjian', 'guohe', 'shunshou',
    'huogong', 'wuzhong', 'wugu', 'taoyuan', 'jiedao', 'bingliang', 'lebu', 'tiesuo', 'zhangba', 'qilin',
    'guanshi', 'fangtian', 'qinglong', 'qinggang', 'chitu', 'dilu', 'zhuahuang', 'hanbing', 'cixiong',
    'guding', 'renwang', 'tengjia', 'baiyin', 'jueying', 'muniu', 'zhuge', 'bagua', 'zhuman', 'qice', 'jieying'];
  for (const n of names) for (let k = 1; k <= 13; k++) v.set(n + k, id++);
  for (const c of ['CTX:zhu', 'CTX:fan', 'CTX:hp1', 'CTX:hp2', 'CTX:hp3', 'CTX:r1', 'CTX:r2', 'CTX:r3']) v.set(c, id++);
  return { map: v, size: id };
}
const _vocab = makeVocab();
export const V = _vocab.map;
export const VOCAB_SIZE = _vocab.size;

// ---------- 网络 ----------
function randn() { let u = 0, v = 0; while (u === 0) u = Math.random(); while (v === 0) v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function zeros(n) { return new Float64Array(n); }
function mat(rows, cols, scale) { const a = new Float64Array(rows * cols); for (let i = 0; i < a.length; i++) a[i] = randn() * scale; return a; }

export class LSTMNet {
  constructor(seed = 1234) {
    this.rngState = seed >>> 0;
    const rnd = () => { this.rngState = (this.rngState * 1664525 + 1013904223) >>> 0; return this.rngState / 4294967296; };
    const rn = () => { let u = 0, v = 0; while (u === 0) u = rnd(); while (v === 0) v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    const sc = (n) => Math.sqrt(2 / n);
    this.emb = new Float64Array(VOCAB_SIZE * EMB);
    for (let i = 0; i < this.emb.length; i++) this.emb[i] = rn() * 0.1;
    // state LSTM: input EMB → H
    this.Wx = mat(4 * H, EMB, sc(EMB)); this.Wh = mat(4 * H, H, sc(H)); this.b = zeros(4 * H);
    // hist LSTM 同结构（独立参数）
    this.Wx2 = mat(4 * H, EMB, sc(EMB)); this.Wh2 = mat(4 * H, H, sc(H)); this.b2 = zeros(4 * H);
    // MLP: [H, H, EMB, 7] → MLP → MLP → 1
    this.W1 = mat(MLP, 2 * H + EMB + 7, sc(2 * H + EMB + 7)); this.b1 = zeros(MLP);
    this.W2 = mat(MLP, MLP, sc(MLP)); this.b2m = zeros(MLP);
    this.W3 = mat(1, MLP, sc(MLP)); this.b3 = zeros(1);
  }

  // ---------- 单步 LSTM ----------
  step(xIds, prevH, prevC, Wx, Wh, b) {
    const T = xIds.length; let h = prevH, c = prevC;
    let last = null;
    for (let t = 0; t < T; t++) {
      const id = xIds[t];
      const x = new Float64Array(EMB);
      for (let e = 0; e < EMB; e++) x[e] = this.emb[id * EMB + e];
      const z = new Float64Array(4 * H);
      for (let g = 0; g < 4 * H; g++) {
        let s = b[g];
        const row = g * EMB;
        for (let e = 0; e < EMB; e++) s += Wx[row + e] * x[e];
        const row2 = g * H;
        for (let k = 0; k < H; k++) s += Wh[row2 + k] * h[k];
        z[g] = s;
      }
      const i_ = new Float64Array(H), f_ = new Float64Array(H), o_ = new Float64Array(H), g_ = new Float64Array(H);
      const cs = new Float64Array(H), hs = new Float64Array(H);
      for (let k = 0; k < H; k++) {
        i_[k] = 1 / (1 + Math.exp(-z[k]));
        f_[k] = 1 / (1 + Math.exp(-z[H + k]));
        o_[k] = 1 / (1 + Math.exp(-z[2 * H + k]));
        g_[k] = Math.tanh(z[3 * H + k]);
        cs[k] = f_[k] * c[k] + i_[k] * g_[k];
        hs[k] = o_[k] * Math.tanh(cs[k]);
      }
      last = { x, hPrev: h, cPrev: c, i_, f_, o_, g_, cs, hs };
      h = hs; c = cs;
    }
    return { h, last };
  }

  // ---------- 前向：state_vec + 候选动作打分 ----------
  forward(stateIds, histIds, actFeats) {
    const z0 = zeros(H), c0 = zeros(H);
    const s = this.step(stateIds, z0, c0, this.Wx, this.Wh, this.b);
    const hst = this.step(histIds.length ? histIds : [V.get('[PAD]')], z0, c0, this.Wx2, this.Wh2, this.b2);
    const hs = s.h, hh = hst.h;
    const sv = new Float64Array(2 * H + EMB + 7);
    for (let k = 0; k < H; k++) sv[k] = hs[k];
    for (let k = 0; k < H; k++) sv[H + k] = hh[k];
    // 动作特征：[card emb(EMB), φ(7)]
    const N = actFeats.length;
    const pre = [], a1 = [], a2 = [], q = [];
    const svEmb = sv; // 已含 emb 位（EMB 长度）由调用方补
    for (let n = 0; n < N; n++) {
      const af = actFeats[n]; // Float64Array(EMB+7)
      const inp = new Float64Array(2 * H + EMB + 7);
      for (let k = 0; k < 2 * H; k++) inp[k] = sv[k];
      for (let k = 0; k < EMB + 7; k++) inp[2 * H + k] = af[k];
      const p1 = new Float64Array(MLP);
      for (let u = 0; u < MLP; u++) { let s1 = this.b1[u]; const row = u * (2 * H + EMB + 7); for (let k = 0; k < inp.length; k++) s1 += this.W1[row + k] * inp[k]; p1[u] = s1 > 0 ? s1 : 0; }
      const p2 = new Float64Array(MLP);
      for (let u = 0; u < MLP; u++) { let s2 = this.b2m[u]; const row = u * MLP; for (let k = 0; k < MLP; k++) s2 += this.W2[row + k] * p1[k]; p2[u] = s2 > 0 ? s2 : 0; }
      let s3 = this.b3[0]; for (let k = 0; k < MLP; k++) s3 += this.W3[k] * p2[k];
      pre.push(inp); a1.push(p1); a2.push(p2); q.push(s3);
    }
    return { q, pre, a1, a2, hst: hs, hhist: hh, stepState: s.last, stepHist: hst.last };
  }

  // ---------- 反向（截断 BPTT：只反传末步 LSTM 单元） ----------
  // loss = (q[chosen] - target)^2 ；返回 loss，按 lr 更新
  trainStep(cache, chosen, target, lr) {
    const q = cache.q, N = q.length;
    const err = q[chosen] - target;
    const loss = err * err;
    const dq = new Float64Array(N); dq[chosen] = 2 * err;
    const dim = 2 * H + EMB + 7;
    const dW1 = zeros(this.W1.length), db1 = zeros(MLP);
    const dW2 = zeros(this.W2.length), db2 = zeros(MLP);
    const dW3 = zeros(this.W3.length), db3 = zeros(1);
    const dInp = new Float64Array(N * dim);
    for (let n = 0; n < N; n++) {
      if (dq[n] === 0) continue;
      const g = dq[n];
      // W3
      for (let k = 0; k < MLP; k++) dW3[k] += g * cache.a2[n][k];
      db3[0] += g;
      // into a2
      const d2 = new Float64Array(MLP);
      for (let k = 0; k < MLP; k++) d2[k] = g * this.W3[k];
      for (let u = 0; u < MLP; u++) if (cache.a2[n][u] <= 0) d2[u] = 0;
      for (let u = 0; u < MLP; u++) { db2[u] += d2[u]; const row = u * MLP; for (let k = 0; k < MLP; k++) dW2[row + k] += d2[u] * cache.a1[n][k]; }
      // into a1
      const d1 = new Float64Array(MLP);
      for (let k = 0; k < MLP; k++) { let s = 0; for (let u = 0; u < MLP; u++) s += this.W2[u * MLP + k] * d2[u]; d1[k] = s; }
      for (let u = 0; u < MLP; u++) if (cache.a1[n][u] <= 0) d1[u] = 0;
      for (let u = 0; u < MLP; u++) { db1[u] += d1[u]; const row = u * dim; for (let k = 0; k < dim; k++) dW1[row + k] += d1[u] * cache.pre[n][k]; }
      // into inp
      for (let k = 0; k < dim; k++) { let s = 0; for (let u = 0; u < MLP; u++) s += this.W1[u * dim + k] * d1[u]; dInp[n * dim + k] = s; }
    }
    // 更新 MLP
    for (let i = 0; i < this.W1.length; i++) this.W1[i] -= lr * dW1[i];
    for (let i = 0; i < MLP; i++) { this.b1[i] -= lr * db1[i]; this.b2m[i] -= lr * db2[i]; }
    for (let i = 0; i < this.W2.length; i++) this.W2[i] -= lr * dW2[i];
    for (let i = 0; i < this.W3.length; i++) this.W3[i] -= lr * dW3[i];
    this.b3[0] -= lr * db3[0];
    // state/hist 的隐状态梯度（只取每个候选的 state 部分，求和后反传到末步 LSTM）
    const dh = zeros(H), dhh = zeros(H);
    for (let n = 0; n < N; n++) {
      for (let k = 0; k < H; k++) dh[k] += dInp[n * dim + k];
      for (let k = 0; k < H; k++) dhh[k] += dInp[n * dim + H + k];
    }
    // 动作分支的 card emb 梯度
    const dEmb = new Float64Array(this.emb.length);
    for (let n = 0; n < N; n++) {
      if (dq[n] === 0) continue;
      const af0 = cache.pre[n]; // 后 EMB 位是 card emb（位置 2H..2H+EMB-1）
      // 需要 card id：调用方在 cache.cardIds 提供
      const cid = cache.cardIds ? cache.cardIds[n] : -1;
      if (cid >= 0) {
        for (let e = 0; e < EMB; e++) dEmb[cid * EMB + e] += dInp[n * dim + 2 * H + e];
      }
    }
    // 反传末步 LSTM（state 与 hist）
    if (cache.stepState) this.bpttOneStep(cache.stepState, dh, this.Wx, this.Wh, this.b, lr);
    if (cache.stepHist) this.bpttOneStep(cache.stepHist, dhh, this.Wx2, this.Wh2, this.b2, lr);
    // emb 更新
    for (let i = 0; i < this.emb.length; i++) this.emb[i] -= lr * dEmb[i];
    return loss;
  }

  bpttOneStep(st, dh, Wx, Wh, b, lr) {
    const { x, hPrev, cPrev, i_, f_, o_, g_, cs, hs } = st;
    // dhs → dcs, do, di, df, dg
    const dcs = new Float64Array(H), dzo = new Float64Array(H), dzi = new Float64Array(H), dzf = new Float64Array(H), dzg = new Float64Array(H);
    for (let k = 0; k < H; k++) {
      const tc = Math.tanh(cs[k]);
      dzo[k] = dh[k] * tc;
      dcs[k] += dh[k] * o_[k] * (1 - tc * tc);
      // 由 dcs 分到 f,i,g（以及经 cPrev 的路径忽略，截断）
      dzf[k] = dcs[k] * cPrev[k];
      dzi[k] = dcs[k] * g_[k];
      dzg[k] = dcs[k] * i_[k];
    }
    const dz = new Float64Array(4 * H);
    for (let k = 0; k < H; k++) {
      dz[k] = dzi[k] * i_[k] * (1 - i_[k]);
      dz[H + k] = dzf[k] * f_[k] * (1 - f_[k]);
      dz[2 * H + k] = dzo[k] * o_[k] * (1 - o_[k]);
      dz[3 * H + k] = dzg[k] * (1 - g_[k] * g_[k]);
    }
    for (let g = 0; g < 4 * H; g++) {
      const d = dz[g];
      if (d === 0) continue;
      const row = g * EMB;
      for (let e = 0; e < EMB; e++) Wx[row + e] -= lr * d * x[e];
      const row2 = g * H;
      for (let k = 0; k < H; k++) Wh[row2 + k] -= lr * d * hPrev[k];
      b[g] -= lr * d;
    }
    // 输入 x 的梯度 → emb（略：用卡的实体 id 更新，由调用方处理；此处按 x 缓存更新 state/hist 序列最后一 token）
    if (st.lastId != null) {
      for (let e = 0; e < EMB; e++) {
        let s = 0;
        for (let g = 0; g < 4 * H; g++) s += Wx[g * EMB + e] * dz[g];
        this.emb[st.lastId * EMB + e] -= lr * s;
      }
    }
  }

  toJSON() {
    return { emb: Array.from(this.emb), Wx: Array.from(this.Wx), Wh: Array.from(this.Wh), b: Array.from(this.b),
      Wx2: Array.from(this.Wx2), Wh2: Array.from(this.Wh2), b2: Array.from(this.b2),
      W1: Array.from(this.W1), b1: Array.from(this.b1), W2: Array.from(this.W2), b2m: Array.from(this.b2m),
      W3: Array.from(this.W3), b3: Array.from(this.b3) };
  }
  fromJSON(j) {
    this.emb = new Float64Array(j.emb); this.Wx = new Float64Array(j.Wx); this.Wh = new Float64Array(j.Wh); this.b = new Float64Array(j.b);
    this.Wx2 = new Float64Array(j.Wx2); this.Wh2 = new Float64Array(j.Wh2); this.b2 = new Float64Array(j.b2);
    this.W1 = new Float64Array(j.W1); this.b1 = new Float64Array(j.b1); this.W2 = new Float64Array(j.W2); this.b2m = new Float64Array(j.b2m);
    this.W3 = new Float64Array(j.W3); this.b3 = new Float64Array(j.b3);
  }
  averageFrom(others) {
    // others: LSTMNet[]
    const keys = ['emb', 'Wx', 'Wh', 'b', 'Wx2', 'Wh2', 'b2', 'W1', 'b1', 'W2', 'b2m', 'W3', 'b3'];
    const k = others.length + 1;
    for (const key of keys) {
      const arr = this[key];
      for (let i = 0; i < arr.length; i++) {
        let s = arr[i];
        for (const o of others) s += o[key][i];
        arr[i] = s / k;
      }
    }
  }
}

// ---------- 数值梯度校验 ----------
export function gradCheck(verbose = true) {
  const net = new LSTMNet(777);
  const stateIds = [V.get('sha7'), V.get('shan3'), V.get('tao2'), V.get('CTX:zhu')];
  const histIds = [V.get('sha5'), V.get('juedou4')];
  const acts = [
    new Float64Array(EMB + 7), new Float64Array(EMB + 7), new Float64Array(EMB + 7),
  ];
  for (let n = 0; n < 3; n++) { for (let e = 0; e < EMB; e++) acts[n][e] = Math.sin(n * 3 + e) * 0.5; for (let f = 0; f < 7; f++) acts[n][EMB + f] = 0.1 * (n + 1) * (f + 1); }
  const cardIds = [V.get('sha7'), V.get('shan3'), V.get('tao2')];
  const chosen = 1, target = 0.7, lr = 0;
  const cache = net.forward(stateIds, histIds, acts);
  cache.cardIds = cardIds;
  // 解析梯度：用 trainStep 内部的不更新版本近似（ler=0 时不改参数，但梯度不可见）
  // 改为小 lr 比较参数变化
  const eps = 1e-4, lrRef = 1e-3;
  // 1) 数值梯度（对某个 W1 参数）
  const idxW1 = 100, idxW3 = 5;
  const lossAt = (mut) => { const c = net.forward(stateIds, histIds, acts); c.cardIds = cardIds; const e = c.q[chosen] - target; return e * e; };
  const base = lossAt();
  const orig1 = net.W1[idxW1];
  net.W1[idxW1] = orig1 + eps; const up = lossAt();
  net.W1[idxW1] = orig1 - eps; const dn = lossAt();
  net.W1[idxW1] = orig1;
  const numGrad1 = (up - dn) / (2 * eps);
  // 2) 解析梯度：仿真一次 ler 更新后反推
  const before = net.W1[idxW1];
  const c2 = net.forward(stateIds, histIds, acts); c2.cardIds = cardIds;
  net.trainStep(c2, chosen, target, lrRef);
  const after = net.W1[idxW1];
  const anaGrad1 = (before - after) / lrRef;
  if (verbose) console.log(`[gradcheck] W1[${idxW1}] num=${numGrad1.toFixed(6)} ana=${anaGrad1.toFixed(6)} ratio=${(anaGrad1 / (numGrad1 || 1e-9)).toFixed(3)} loss=${base.toFixed(4)}`);
  return { numGrad1, anaGrad1, loss: base };
}

if (process.argv[2] === 'check') gradCheck();