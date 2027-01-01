# Sparse lazy-memory experiment

This is a deterministic, falsifiable test of one claim:

> Lana can keep a large learned collection on storage while activating one
> small learned module for an individual prediction.

It does not change Lana, its compiler, VM, or semantics. It uses the existing
`std/ml` models, lazy datasets, files, and ordinary Lana control flow.

## Task

Each run generates 100,000 deterministic 16-feature binary-classification
examples. A hidden regime is one of 8, 32, 128, 512, or 2,048 values. The
first 11 ordinary numeric features encode that regime as signed bits; they are
input features, not a supplied `regime` field. Five remaining features are
signals. Every regime has its own one-signal threshold rule.

The fixed split gives each regime 16 training and 16 validation examples. The
held-out evaluation sample is exactly 8,192 rows, balanced over all regimes.
The known regime is retained only to partition training and to implement the
perfect-router ablation.

## Models and residency boundary

Dense is one 16-input `logistic_binary` model. Sparse uses a fused hierarchy:
a resident root router selects an 8-expert bank, then only that bank's fused
three-bit router is loaded or cached before selecting one 5-input
`logistic_binary` expert. Root and bank scores use one matrix operation each;
their score-at-zero decisions equal the previous logistic probability-at-0.5
decisions.

Each expert is an independent `models/<count>/expert-<id>.json` artifact. The
root router and small JSON index are loaded before sparse inference; the
selected bank router and expert are read only on their respective cache misses.
The expert LRU cache has size 0, 1, or 4. This is real file-level lazy
retrieval, not keeping all expert tensors in a single resident model. A process
may still retain allocator pages after an expert is evicted, so macOS RSS is
measured and reported rather than inferred.

Parameter accounting includes the router, selected expert, full expert set,
and stored index. Timing includes router selection and expert deserialization.

## Run

Build Lana, then run the experiment:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
experiments/sparse_memory/run.sh
```

Use another build or stop after a verified smaller scale:

```bash
LANA_BUILD_DIR=/path/to/build SPARSE_MEMORY_MAX_EXPERTS=32 \
  experiments/sparse_memory/run.sh
```

The runner keeps the VM's 256 MiB and 50,000,000-instruction limits. It runs
8, then 32, then 128, 512, and 2,048 after the prior count finishes. Dense
training uses 20 full-batch steps through 128 experts and one step at 512+ to
stay within that unchanged instruction limit; results retain this limitation.
A limit failure writes `blocked-<count>.json`, preserves completed smaller
runs, and does not replace distinct experts with copied weights.

The new `results/run.*` directory contains source logs, model files, exact
8,192-row quality shards, benchmark JSON, RSS captures, `summary.json`, and
`summary.md`. These are machine-local measurements.

## Configurations and measurements

At 8 experts, the identical held-out rows compare Dense, Sparse-4, Random-4,
Perfect-4, and All-expert. Random-4 uses a deterministic random route;
Perfect-4 uses the retained synthetic regime only as an upper-bound control;
All-expert evaluates every expert and averages the predictions.

Every count benchmarks Dense and learned Sparse with caches 0, 1, and 4 in
cold, warm, and throughput phases. The summary records accuracy, Brier loss,
router accuracy, total/active parameters, stored bytes, peak and warm RSS,
baseline and incremental RSS, cold/warm latency, predictions/sec, router and
expert-load latency, cache hit/miss rates, and:

```text
capacity_ratio   = sparse total parameters / dense total parameters
activation_ratio = sparse active parameters / sparse total parameters
memory_ratio     = sparse peak RSS / dense peak RSS
speed_ratio      = dense warm latency / sparse warm latency
routing_fraction = router latency / sparse total latency
```

`SUPPORTED` requires at least 10x capacity, within one percentage point of the
matching dense accuracy, less than 2x measured peak RSS, and at least half the
dense warm speed. A partial scaling curve is `PROMISING`; poor quality or a
proportional working-set increase is `REJECTED`.
