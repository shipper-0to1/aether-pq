# AetherPQ

**Pure TypeScript Product Quantization + IVF Approximate Nearest Neighbor search.**

Zero runtime dependencies. Runs in Node, browsers, and edge runtimes.
Designed for embedding search, RAG retrieval, and on-device vector indexes.

## Why this exists

Most ANN libraries (Faiss, ScaNN, HNSWlib) are native C++/CUDA bindings.
AetherPQ gives you the core ideas of Product Quantization and Inverted File indexes
in a few hundred lines of readable TypeScript so you can:

- Ship compressed vector indexes to the browser / edge
- Understand and experiment with PQ / IVF without a native toolchain
- Embed a small ANN engine inside agents, notebooks, or serverless functions

## Features

| Feature | Status |
|---------|--------|
| Product Quantization (PQ) | ✅ |
| Asymmetric Distance Computation (ADC) | ✅ |
| IVF coarse quantizer + residual PQ | ✅ |
| k-means++ style training | ✅ |
| Pure TypeScript, no deps | ✅ |
| Deterministic seeded RNG support | ✅ |

## Install

```bash
npm install aether-pq
# or just copy src/ — it's tiny
```

## Quick start

```ts
import { ProductQuantizer, IVFPQ } from "aether-pq";

// --- Plain PQ ---
const pq = new ProductQuantizer({ m: 8, k: 256 }); // 8 bytes / vector
pq.train(trainVectors);                            // Float32Array[]
const index = pq.buildIndex(databaseVectors, ids);
const results = pq.search(index, queryVector, 10);

// --- IVF + PQ (recommended for >10k vectors) ---
const ivf = new IVFPQ({
  nlist: 64,
  pq: { m: 8, k: 256 },
  residual: true,
});
ivf.train(trainVectors);
const ivfIndex = ivf.buildIndex(databaseVectors, ids);
const hits = ivf.search(ivfIndex, queryVector, /* topK */ 10, /* nprobe */ 8);
```

## How it works

**Product Quantization** splits a `D`-dimensional vector into `M` subspaces of `D/M` dimensions.
Each subspace is quantized with a codebook of `K` centroids (usually `K = 256` so codes fit in one byte).
A vector becomes `M` bytes instead of `D × 4` bytes.

At query time we use **Asymmetric Distance Computation**: the query stays in float space,
we precompute a distance table from the query subspaces to every codebook entry,
then sum table lookups using the stored codes. This is extremely cache-friendly.

**IVF** adds a coarse quantizer (k-means on the full vectors). The database is partitioned
into `nlist` inverted lists. Queries only scan the `nprobe` nearest lists, giving
both compression *and* sub-linear search cost.

## Memory example

| Vectors | Dim | Raw float32 | PQ m=8, k=256 | Compression |
|---------|-----|-------------|----------------|-------------|
| 100 000 | 768 | ~293 MB     | ~0.76 MB       | ~385×       |
| 1 000 000 | 384 | ~1.46 GB  | ~7.6 MB        | ~192×       |

(Actual recall depends on data distribution, `m`, `k`, and `nprobe`.)

## Demo

```bash
node demo/run.mjs
```

Runs a synthetic 4 k × 64-d experiment, trains PQ, measures recall@10 and latency.

## API surface

- `ProductQuantizer` — train, encode, ADC table, search
- `IVFPQ` — coarse + residual PQ, list probing
- `kmeans` — exposed for custom pipelines
- Small math helpers (`l2Distance`, `normalize`, …)

## License

MIT
