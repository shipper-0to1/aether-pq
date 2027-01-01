/**
 * Lightweight linear algebra primitives optimized for PQ/IVF.
 * No external deps — pure TS, works in browser & Node.
 */

export function l2Distance(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

export function l2Squared(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

export function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function norm(v: Float32Array): number {
  return Math.sqrt(dot(v, v));
}

export function normalize(v: Float32Array): Float32Array {
  const n = norm(v);
  if (n === 0) return v.slice() as Float32Array;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

/** Sample k distinct random indices from [0, n) */
export function sampleIndices(n: number, k: number, rng: () => number = Math.random): number[] {
  if (k >= n) return Array.from({ length: n }, (_, i) => i);
  const indices = new Set<number>();
  while (indices.size < k) {
    indices.add(Math.floor(rng() * n));
  }
  return Array.from(indices);
}

/** Fisher-Yates shuffle (in-place) */
export function shuffle<T>(arr: T[], rng: () => number = Math.random): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

export function meanVector(vectors: Float32Array[], dim: number): Float32Array {
  const mean = new Float32Array(dim);
  if (vectors.length === 0) return mean;
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) mean[i] += v[i];
  }
  const inv = 1 / vectors.length;
  for (let i = 0; i < dim; i++) mean[i] *= inv;
  return mean;
}
