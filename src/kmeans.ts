/**
 * Mini-batch / Lloyd k-means for codebook training.
 * Deterministic when seeded via rng.
 */

import { l2Squared, sampleIndices, meanVector } from "./math.js";

export interface KMeansResult {
  centroids: Float32Array[];
  assignments: Uint32Array;
  inertia: number;
  iterations: number;
}

export interface KMeansOptions {
  maxIterations?: number;
  tolerance?: number;
  /** Optional seeded RNG for reproducibility */
  rng?: () => number;
  /** Early stop if assignment change ratio < this */
  assignmentChangeThreshold?: number;
}

/**
 * Classic Lloyd k-means with k-means++ style init (simplified).
 */
export function kmeans(
  data: Float32Array[],
  k: number,
  options: KMeansOptions = {}
): KMeansResult {
  const {
    maxIterations = 25,
    tolerance = 1e-4,
    rng = Math.random,
    assignmentChangeThreshold = 0.01,
  } = options;

  if (data.length === 0) throw new Error("kmeans: empty data");
  if (k <= 0) throw new Error("kmeans: k must be > 0");
  if (k > data.length) k = data.length;

  const dim = data[0].length;
  const n = data.length;

  // k-means++ style initialization (first centroid random, subsequent proportional to distance)
  const centroids: Float32Array[] = [];
  const firstIdx = Math.floor(rng() * n);
  centroids.push(new Float32Array(data[firstIdx]));

  const distSq = new Float64Array(n);
  for (let c = 1; c < k; c++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      let minD = Infinity;
      for (const cent of centroids) {
        const d = l2Squared(data[i], cent);
        if (d < minD) minD = d;
      }
      distSq[i] = minD;
      sum += minD;
    }
    // Sample next centroid proportional to dist²
    let r = rng() * sum;
    let chosen = 0;
    for (let i = 0; i < n; i++) {
      r -= distSq[i];
      if (r <= 0) {
        chosen = i;
        break;
      }
    }
    centroids.push(new Float32Array(data[chosen]));
  }

  const assignments = new Uint32Array(n);
  let prevInertia = Infinity;
  let iterations = 0;

  for (let iter = 0; iter < maxIterations; iter++) {
    iterations = iter + 1;
    // Assignment step
    let changed = 0;
    let inertia = 0;
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = l2Squared(data[i], centroids[c]);
        if (d < bestD) {
          bestD = d;
          best = c;
        }
      }
      if (assignments[i] !== best) changed++;
      assignments[i] = best;
      inertia += bestD;
    }

    // Update step
    const counts = new Uint32Array(k);
    const newCentroids = Array.from({ length: k }, () => new Float32Array(dim));
    for (let i = 0; i < n; i++) {
      const c = assignments[i];
      counts[c]++;
      const v = data[i];
      const cent = newCentroids[c];
      for (let d = 0; d < dim; d++) cent[d] += v[d];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] === 0) {
        // Re-seed empty cluster
        const idx = Math.floor(rng() * n);
        newCentroids[c] = new Float32Array(data[idx]);
      } else {
        const inv = 1 / counts[c];
        for (let d = 0; d < dim; d++) newCentroids[c][d] *= inv;
      }
      centroids[c] = new Float32Array(newCentroids[c]);
    }

    const changeRatio = changed / n;
    const inertiaDelta = Math.abs(prevInertia - inertia) / (prevInertia + 1e-12);
    prevInertia = inertia;

    if (changeRatio < assignmentChangeThreshold || inertiaDelta < tolerance) {
      break;
    }
  }

  // Final inertia
  let finalInertia = 0;
  for (let i = 0; i < n; i++) {
    finalInertia += l2Squared(data[i], centroids[assignments[i]]);
  }

  return { centroids, assignments, inertia: finalInertia, iterations };
}
