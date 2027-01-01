/**
 * Inverted File Index (IVF) + Product Quantization.
 *
 * Coarse quantizer (k-means on full vectors) partitions the space into
 * nlist cells. Each cell stores PQ-encoded residual or original vectors.
 * At query time we probe the nprobe nearest cells and run ADC only inside them.
 *
 * This gives both speed (scan only a fraction of the database) and
 * the memory compression of PQ.
 */

import { kmeans } from "./kmeans.js";
import { ProductQuantizer, type PQIndex, type PQConfig } from "./pq.js";
import { l2Squared } from "./math.js";

export interface IVFConfig {
  /** Number of coarse clusters (inverted lists) */
  nlist: number;
  /** PQ config */
  pq: PQConfig;
  /** Whether to quantize residuals (true) or original vectors (false) */
  residual?: boolean;
  maxIterations?: number;
  rng?: () => number;
}

export interface IVFIndex {
  nlist: number;
  residual: boolean;
  /** Coarse centroids */
  coarseCentroids: Float32Array[];
  /** Per-list PQ codes */
  lists: {
    codes: Uint8Array[];
    ids: (string | number)[];
    /** Original vector indices for residual reconstruction if needed */
    vectorIndices: number[];
  }[];
  pq: ProductQuantizer;
  dim: number;
}

export class IVFPQ {
  private nlist: number;
  private residual: boolean;
  private pqConfig: PQConfig;
  private maxIterations: number;
  private rng: () => number;
  private coarseCentroids: Float32Array[] | null = null;
  private pq: ProductQuantizer;
  private dim = 0;

  constructor(config: IVFConfig) {
    if (config.nlist < 1) throw new Error("nlist must be >= 1");
    this.nlist = config.nlist;
    this.residual = config.residual ?? true;
    this.pqConfig = config.pq;
    this.maxIterations = config.maxIterations ?? 20;
    this.rng = config.rng ?? Math.random;
    this.pq = new ProductQuantizer(config.pq);
  }

  /**
   * Train coarse quantizer + PQ codebooks.
   * `trainVectors` should be a representative sample of the full dataset.
   */
  train(trainVectors: Float32Array[]): this {
    if (trainVectors.length === 0) throw new Error("empty training set");
    this.dim = trainVectors[0].length;

    // 1. Coarse quantizer
    const { centroids } = kmeans(trainVectors, this.nlist, {
      maxIterations: this.maxIterations,
      rng: this.rng,
    });
    this.coarseCentroids = centroids;

    // 2. Assign training vectors to lists and (optionally) compute residuals
    const residuals: Float32Array[] = [];
    for (const v of trainVectors) {
      const listId = this.assignList(v);
      if (this.residual) {
        const cent = centroids[listId];
        const r = new Float32Array(this.dim);
        for (let i = 0; i < this.dim; i++) r[i] = v[i] - cent[i];
        residuals.push(r);
      } else {
        residuals.push(v);
      }
    }

    // 3. Train PQ on residuals / original
    this.pq.train(residuals);
    return this;
  }

  /** Assign a vector to the nearest coarse centroid. */
  assignList(vector: Float32Array): number {
    this.ensureTrained();
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < this.nlist; i++) {
      const d = l2Squared(vector, this.coarseCentroids![i]);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }

  /**
   * Build the inverted lists from the full dataset.
   */
  buildIndex(vectors: Float32Array[], ids?: (string | number)[]): IVFIndex {
    this.ensureTrained();
    const lists = Array.from({ length: this.nlist }, () => ({
      codes: [] as Uint8Array[],
      ids: [] as (string | number)[],
      vectorIndices: [] as number[],
    }));

    for (let i = 0; i < vectors.length; i++) {
      const v = vectors[i];
      const listId = this.assignList(v);
      let toEncode = v;
      if (this.residual) {
        const cent = this.coarseCentroids![listId];
        toEncode = new Float32Array(this.dim);
        for (let d = 0; d < this.dim; d++) toEncode[d] = v[d] - cent[d];
      }
      const code = this.pq.encode(toEncode);
      lists[listId].codes.push(code);
      lists[listId].ids.push(ids ? ids[i] : i);
      lists[listId].vectorIndices.push(i);
    }

    return {
      nlist: this.nlist,
      residual: this.residual,
      coarseCentroids: this.coarseCentroids!,
      lists,
      pq: this.pq,
      dim: this.dim,
    };
  }

  /**
   * Search: probe the nprobe nearest lists, run ADC inside them, return topK.
   */
  search(
    index: IVFIndex,
    query: Float32Array,
    topK: number = 10,
    nprobe: number = 8
  ): { id: string | number; distance: number; listId: number }[] {
    if (query.length !== index.dim) throw new Error("dimension mismatch");

    // Find nprobe nearest coarse centroids
    const listDists: { id: number; distance: number }[] = [];
    for (let i = 0; i < index.nlist; i++) {
      listDists.push({ id: i, distance: l2Squared(query, index.coarseCentroids[i]) });
    }
    listDists.sort((a, b) => a.distance - b.distance);
    const probes = listDists.slice(0, Math.min(nprobe, index.nlist));

    // For residual quantization we need to adjust the query per list
    const candidates: { id: string | number; distance: number; listId: number }[] = [];

    for (const { id: listId } of probes) {
      const list = index.lists[listId];
      if (list.codes.length === 0) continue;

      let q = query;
      if (index.residual) {
        const cent = index.coarseCentroids[listId];
        q = new Float32Array(index.dim);
        for (let d = 0; d < index.dim; d++) q[d] = query[d] - cent[d];
      }

      const table = index.pq.computeADCTable(q);
      for (let j = 0; j < list.codes.length; j++) {
        const distSq = index.pq.adcDistance(table, list.codes[j]);
        candidates.push({
          id: list.ids[j],
          distance: Math.sqrt(distSq),
          listId,
        });
      }
    }

    candidates.sort((a, b) => a.distance - b.distance);
    return candidates.slice(0, topK);
  }

  private ensureTrained() {
    if (!this.coarseCentroids) throw new Error("IVFPQ not trained");
  }
}
