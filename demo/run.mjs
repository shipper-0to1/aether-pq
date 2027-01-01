/**
 * AetherPQ live demo — synthetic vectors, train, search, recall measurement.
 */

function l2Squared(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

function kmeans(data, k, maxIter = 15) {
  const n = data.length;
  const dim = data[0].length;
  const centroids = [];
  const used = new Set();
  while (centroids.length < k) {
    const i = Math.floor(Math.random() * n);
    if (!used.has(i)) {
      used.add(i);
      centroids.push(Float32Array.from(data[i]));
    }
  }
  const assign = new Uint32Array(n);
  for (let iter = 0; iter < maxIter; iter++) {
    for (let i = 0; i < n; i++) {
      let best = 0, bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = l2Squared(data[i], centroids[c]);
        if (d < bestD) { bestD = d; best = c; }
      }
      assign[i] = best;
    }
    const sums = Array.from({ length: k }, () => new Float32Array(dim));
    const counts = new Uint32Array(k);
    for (let i = 0; i < n; i++) {
      const c = assign[i];
      counts[c]++;
      for (let d = 0; d < dim; d++) sums[c][d] += data[i][d];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] === 0) continue;
      for (let d = 0; d < dim; d++) centroids[c][d] = sums[c][d] / counts[c];
    }
  }
  return centroids;
}

class MiniPQ {
  constructor(m, k) {
    this.m = m; this.k = k; this.codebooks = null; this.subDim = 0; this.dim = 0;
  }
  train(vectors) {
    this.dim = vectors[0].length;
    this.subDim = this.dim / this.m;
    this.codebooks = [];
    for (let s = 0; s < this.m; s++) {
      const sub = vectors.map(v => {
        const out = new Float32Array(this.subDim);
        const off = s * this.subDim;
        for (let i = 0; i < this.subDim; i++) out[i] = v[off + i];
        return out;
      });
      this.codebooks.push(kmeans(sub, this.k));
    }
  }
  encode(v) {
    const codes = new Uint8Array(this.m);
    for (let s = 0; s < this.m; s++) {
      const off = s * this.subDim;
      let best = 0, bestD = Infinity;
      for (let c = 0; c < this.k; c++) {
        let d = 0;
        const cent = this.codebooks[s][c];
        for (let i = 0; i < this.subDim; i++) {
          const diff = v[off + i] - cent[i];
          d += diff * diff;
        }
        if (d < bestD) { bestD = d; best = c; }
      }
      codes[s] = best;
    }
    return codes;
  }
  adcTable(q) {
    const t = new Float32Array(this.m * this.k);
    for (let s = 0; s < this.m; s++) {
      const off = s * this.subDim;
      for (let c = 0; c < this.k; c++) {
        let d = 0;
        const cent = this.codebooks[s][c];
        for (let i = 0; i < this.subDim; i++) {
          const diff = q[off + i] - cent[i];
          d += diff * diff;
        }
        t[s * this.k + c] = d;
      }
    }
    return t;
  }
  adc(table, codes) {
    let s = 0;
    for (let i = 0; i < this.m; i++) s += table[i * this.k + codes[i]];
    return s;
  }
}

// ---------- Demo ----------
const DIM = 64;
const N = 4000;
const NQ = 50;
const M = 8;      // 8 subspaces → 8 bytes/vector
const K = 64;     // 64 centroids per subspace
const TOPK = 10;

console.log("AetherPQ Demo — Product Quantization ANN");
console.log("========================================");
console.log(`Vectors: ${N} × ${DIM}d | Queries: ${NQ} | PQ: m=${M}, k=${K} → ${M} bytes/vector`);

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const db = [];
for (let i = 0; i < N; i++) {
  const v = new Float32Array(DIM);
  const center = i < N / 2 ? 0.8 : -0.8;
  for (let d = 0; d < DIM; d++) v[d] = center + randn() * 0.35;
  db.push(v);
}

const queries = [];
for (let i = 0; i < NQ; i++) {
  const v = new Float32Array(DIM);
  const center = Math.random() > 0.5 ? 0.8 : -0.8;
  for (let d = 0; d < DIM; d++) v[d] = center + randn() * 0.35;
  queries.push(v);
}

function bruteTopK(q, k) {
  const scores = db.map((v, i) => ({ i, d: l2Squared(q, v) }));
  scores.sort((a, b) => a.d - b.d);
  return scores.slice(0, k).map(s => s.i);
}

console.log("\nComputing ground truth (brute force)...");
const gt = queries.map(q => bruteTopK(q, TOPK));

console.log("Training Product Quantizer...");
const t0 = performance.now();
const pq = new MiniPQ(M, K);
pq.train(db.slice(0, 1500));
const tTrain = performance.now() - t0;
console.log(`  train time: ${tTrain.toFixed(1)} ms`);

console.log("Encoding database...");
const t1 = performance.now();
const codes = db.map(v => pq.encode(v));
const tEncode = performance.now() - t1;
console.log(`  encode time: ${tEncode.toFixed(1)} ms  (${(tEncode / N * 1000).toFixed(1)} µs/vec)`);

console.log("Searching...");
let hits = 0;
const t2 = performance.now();
for (let qi = 0; qi < NQ; qi++) {
  const table = pq.adcTable(queries[qi]);
  const scores = codes.map((c, i) => ({ i, d: pq.adc(table, c) }));
  scores.sort((a, b) => a.d - b.d);
  const pred = scores.slice(0, TOPK).map(s => s.i);
  const gset = new Set(gt[qi]);
  for (const p of pred) if (gset.has(p)) hits++;
}
const tSearch = performance.now() - t2;
const recall = hits / (NQ * TOPK);

console.log(`  search time: ${tSearch.toFixed(1)} ms  (${(tSearch / NQ).toFixed(2)} ms/query)`);
console.log(`\nRecall@${TOPK}: ${(recall * 100).toFixed(1)}%`);
console.log(`Memory: ${N} vectors × ${M} bytes = ${((N * M) / 1024).toFixed(1)} KB (vs ${(N * DIM * 4 / 1024).toFixed(1)} KB float32)`);
console.log("\n✓ Demo complete — AetherPQ is alive.");
