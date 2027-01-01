/**
 * Product Quantization (PQ) encoder + Asymmetric Distance Computation (ADC).
 *
 * Classic Jegou et al. approach:
 *   - Split D-dimensional vectors into M subspaces of D/M dims each
 *   - Train a codebook of K centroids per subspace (usually K=256 → 1 byte)
 *   - Encode each vector as M codes (M bytes total)
 *   - Search uses precomputed distance tables (ADC)
 */

import { kmeans } from "./kmeans.js";
import { l2Squared } from "./math.js";

export interface PQConfig {
  /** Number of subspaces (M). Must divide dimension. */
  m: number;
  /** Number of centroids per subspace (K). Typically 256. */
  k: number;
  /** Max k-means iterations when training */
  maxIterations?: number;
  /** Seeded RNG for reproducibility */
  rng?: () => number;
}

export interface PQIndex {
  config: Required<Pick<PQConfig, "m" | "k">> & { dim: number; subDim: number };
  /** codebooks[m][k][subDim] */
  codebooks: Float32Array[][];
  /** Encoded codes: codes[i] is Uint8Array of length M */
  codes: Uint8Array[];
  /** Optional original ids / metadata */
  ids: (string | number)[];
}

export class ProductQuantizer {
  readonly m: number;
  readonly k: number;
  readonly maxIterations: number;
  private rng: () => number;
  private codebooks: Float32Array[][] | null = null;
  private dim = 0;
  private subDim = 0;

  constructor(config: PQConfig) {
    if (config.m < 1) throw new Error("m must be >= 1");
    if (config.k < 2 || config.k > 256) throw new Error("k must be in [2, 256]");
    this.m = config.m;
    this.k = config.k;
    this.maxIterations = config.maxIterations ?? 20;
    this.rng = config.rng ?? Math.random;
  }

  /**
   * Train codebooks on a set of training vectors.
   * Vectors must all have the same dimension and dim % m === 0.
   */
  train(vectors: Float32Array[]): this {
    if (vectors.length === 0) throw new Error("train: empty vectors");
    this.dim = vectors[0].length;
    if (this.dim % this.m !== 0) {
      throw new Error(`dimension ${this.dim} is not divisible by m=${this.m}`);
    }
    this.subDim = this.dim / this.m;

    this.codebooks = [];
    for (let s = 0; s < this.m; s++) {
      const subspace: Float32Array[] = vectors.map((v) => {
        const sub = new Float32Array(this.subDim);
        const offset = s * this.subDim;
        for (let d = 0; d < this.subDim; d++) sub[d] = v[offset + d];
        return sub;
      });
      const { centroids } = kmeans(subspace, this.k, {
        maxIterations: this.maxIterations,
        rng: this.rng,
      });
      this.codebooks.push(centroids);
    }
    return this;
  }

  /** Encode a single vector into M codes (Uint8Array). */
  encode(vector: Float32Array): Uint8Array {
    this.ensureTrained();
    if (vector.length !== this.dim) throw new Error("dimension mismatch");
    const codes = new Uint8Array(this.m);
    for (let s = 0; s < this.m; s++) {
      const offset = s * this.subDim;
      let best = 0;
      let bestD = Infinity;
      const cb = this.codebooks![s];
      for (let c = 0; c < this.k; c++) {
        let d = 0;
        const cent = cb[c];
        for (let i = 0; i < this.subDim; i++) {
          const diff = vector[offset + i] - cent[i];
          d += diff * diff;
        }
        if (d < bestD) {
          bestD = d;
          best = c;
        }
      }
      codes[s] = best;
    }
    return codes;
  }

  encodeMany(vectors: Float32Array[]): Uint8Array[] {
    return vectors.map((v) => this.encode(v));
  }

  /**
   * Build a full PQ index from vectors + optional ids.
   */
  buildIndex(vectors: Float32Array[], ids?: (string | number)[]): PQIndex {
    this.ensureTrained();
    const codes = this.encodeMany(vectors);
    return {
      config: { m: this.m, k: this.k, dim: this.dim, subDim: this.subDim },
      codebooks: this.codebooks!,
      codes,
      ids: ids ?? vectors.map((_, i) => i),
    };
  }

  /**
   * Asymmetric Distance Computation table.
   * For a query, precompute distance from query subspace to every centroid.
   * Returns Float32Array of shape [m * k] (row-major: subspace major).
   */
  computeADCTable(query: Float32Array): Float32Array {
    this.ensureTrained();
    if (query.length !== this.dim) throw new Error("dimension mismatch");
    const table = new Float32Array(this.m * this.k);
    for (let s = 0; s < this.m; s++) {
      const offset = s * this.subDim;
      const base = s * this.k;
      const cb = this.codebooks![s];
      for (let c = 0; c < this.k; c++) {
        let d = 0;
        const cent = cb[c];
        for (let i = 0; i < this.subDim; i++) {
          const diff = query[offset + i] - cent[i];
          d += diff * diff;
        }
        table[base + c] = d;
      }
    }
    return table;
  }

  /**
   * Approximate squared L2 distance using a precomputed ADC table + codes.
   */
  adcDistance(table: Float32Array, codes: Uint8Array): number {
    let sum = 0;
    for (let s = 0; s < this.m; s++) {
      sum += table[s * this.k + codes[s]];
    }
    return sum;
  }

  /**
   * Search the index for the top-k nearest neighbors of the query.
   * Returns array of { id, distance } sorted by ascending approximate distance.
   */
  search(
    index: PQIndex,
    query: Float32Array,
    topK: number = 10
  ): { id: string | number; distance: number; index: number }[] {
    const table = this.computeADCTable(query);
    const n = index.codes.length;
    const scores: { idx: number; dist: number }[] = [];
    for (let i = 0; i < n; i++) {
      scores.push({ idx: i, dist: this.adcDistance(table, index.codes[i]) });
    }
    scores.sort((a, b) => a.dist - b.dist);
    const k = Math.min(topK, n);
    return scores.slice(0, k).map((s) => ({
      id: index.ids[s.idx],
      distance: Math.sqrt(s.dist), // return real L2 approx
      index: s.idx,
    }));
  }

  getCodebooks(): Float32Array[][] | null {
    return this.codebooks;
  }

  private ensureTrained() {
    if (!this.codebooks) throw new Error("ProductQuantizer not trained — call train() first");
  }
}
