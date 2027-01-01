/**
 * AetherPQ — Product Quantization + IVF Approximate Nearest Neighbor
 *
 * Pure TypeScript, zero runtime dependencies.
 * Designed for edge, browser, and Node.js vector search workloads.
 */

export { ProductQuantizer } from "./pq.js";
export type { PQConfig, PQIndex } from "./pq.js";

export { IVFPQ } from "./ivf.js";
export type { IVFConfig, IVFIndex } from "./ivf.js";

export { kmeans } from "./kmeans.js";
export type { KMeansResult, KMeansOptions } from "./kmeans.js";

export {
  l2Distance,
  l2Squared,
  dot,
  norm,
  normalize,
  sampleIndices,
  shuffle,
  meanVector,
} from "./math.js";
