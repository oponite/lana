# LPLM versus a single-block Transformer

## 1. Result and question

LPLM reached **74.2%** exact accuracy on new role combinations. The Transformer reached **67.4%**. A simple lexical count-and-copy baseline matched LPLM at **74.2%**. This result does not establish a prediction benefit from graphs.

LPLM fit took **2.901 s**. The Transformer's 20-epoch run took **6.296 s**, including validation checkpoint selection. Median CPU prediction time from raw text was **1.156 ms** for LPLM and **0.160 ms** for the Transformer. LPLM trained faster but predicted more slowly.

The experiment tested two claims:

1. **H1:** LPLM gives better accuracy for its training and inference cost on this task.
2. **H2:** Large enough GPU graph batches recover the cost of transfer and synchronization.

H1 has mixed results: training and inference costs favor different systems. H2 was not supported by the measured graph workloads. Fast graph traversal alone would not establish language understanding.

These are recorded results from one machine, one data seed, one training seed, one grammar, and one model configuration. This document rewrite does not rerun or refresh them.

## 2. How the systems work

### Lana implementation and authority

The original implementation review covered Lana's semantics and specification documents, compiler, Rust VM/runtime, `stdlib/{core,rules}.lana`, regression fixtures, and Python/Rust bridge. It also reviewed the then-present `semantics-2.md` and `semantics-2.1-draft.md` as proposals, not language authority.

Lana's authority order is `docs/papers/semantics.md`, `docs/spec/SPEC.md`, `docs/spec/BYTECODE.md`, then `docs/spec/VM.md`. Syntax changes must also satisfy `docs/spec/SYNTAX.md`. This experiment changed no source syntax, bytecode, compiler, VM, or production standard library.

Lana tokenizes and parses text, builds and validates event graphs, finds edges, matches predicates, binds variables, substitutes values, applies rules, updates counts, calculates probabilities, selects predictions, and generates text. Repeated uses of a variable must bind to the same value.

Graph nodes have integer tags for entities, events, and properties. Edges are flat triples of numeric node and role IDs in VM arrays. They are not packed int32 storage. Node labels and event indices preserve predicates and roles. Rule results retain original semantic edge IDs; those edges are separate from Lana's computational provenance.

The code reuses maps, arrays, strings, JSON, assertions, imports, and the existing persistent worker. Lana's finite `Information`, Joint/kernel inference, and bounded rule learners do not provide this parser or streaming count model. Counts and probabilities use ordinary arrays; `STATE` is not treated as a general categorical distribution, and JSON is not silently converted to `Information`.

### Rules and predictions

The declared domain rule is `GIVE(a,b,x) → RECEIVED(b,x)` at the same event. Its result keeps the giver, recipient, and theme edge IDs and the event ID. SHOW, a graph path, a probability, or a later event does not prove reading or ownership.

Missing, ambiguous, unsupported, predicted, and entailed results remain separate. “Entailed” means the declared rule proves the result from its premises. Ambiguous participants get no default values. Predictions include their role bindings and separately labeled rule conclusions.

### LPLM learning

LPLM counts continuation classes by the active predicate and whether the modifier is red. It uses additive smoothing with `alpha=0.5`: each class receives a small extra count before probabilities are calculated.

Participant IDs come directly from role bindings. LPLM does not learn name-specific transitions. Saved state includes count cells, observation count, alpha, schema version, and class count. Counts and schema are validated before prediction.

The hand-written grammar, role mappings, and rule give LPLM prior knowledge that the Transformer must learn from examples.

### Hybrid CPU/GPU path

Lana parses raw text into full graphs. PyTorch packs the edges and uses the available GPU to select active-event role edges, preserving their original IDs. Lana validates the selected graph, binds roles, calculates probabilities, applies rules to the original graph, and generates text.

Hybrid timings include graph construction, transport, allocation, CPU↔GPU copies, synchronization, and generation. A machine without a GPU uses CPU mode. Unsupported hybrid role selection warns, falls back to CPU, and records why. Separate kernel tests measure batched reachability over typed edges using NumPy and CPU/GPU tensors.

### Transformer

The Transformer starts with random weights and receives raw tokens without graph or role features. It has **63,333 trainable parameters**:

| Setting | Value |
| --- | --- |
| Attention blocks | 1, bidirectional |
| Hidden dimensions | 64 |
| Attention heads | 4 |
| Feedforward layer | 128 dimensions, GELU |
| Positions | Up to 257, including CLS |
| Other layers | Two residual connections, layer norms, no dropout |
| Output heads | Three categorical heads |
| Optimizer | AdamW, learning rate 0.003, weight decay 0.01 |
| Batch size | 128 |
| Training | 20 epochs on CPU, four PyTorch threads |

All embeddings and layers train from scratch. The run keeps the checkpoint with the highest exact validation accuracy; ties keep the earliest checkpoint. Both systems use the same rules to turn predicted tuples into sentences.

### Lexical baseline

The lexical baseline reads the last clause's verb and red modifier, counts outcomes, and copies participants from fixed grammar positions. It uses the same smoothing as LPLM. It builds no graph and applies no symbolic rule. Its purpose is to test whether simple statistics and copying are enough.

## 3. Data and scoring

The data has 10,000 training examples and 1,000 examples each for validation, in-distribution testing, and compositional testing. Each input has two to four clauses, shared participants, zero to three arguments per event, and optional one-word properties. The final clause is the active event.

GIVE, SHOW, TAKE, SLEEP, and RAIN each have two possible continuation classes. The preferred continuation has probability 0.75, reduced to 0.25 when the modifier is red. LPLM learns these probabilities. They describe synthetic sampling, not real-world language.

### Grammar

The vocabulary has 105 case-sensitive word and punctuation tokens, including 65 names, 24 objects, and 8 adjectives. The clause templates are:

```text
Name gave/showed Name a [adjective] object.
Name took a [adjective] object.
Name slept.
It rained.
```

Clauses must be separated by periods. Each noun names one object identity, so two distinct books cannot be represented. Pronouns, negation, passive voice, unknown words, coordination within clauses, free word order, and open vocabulary are unsupported.

For example, “Alice gave Bob a book.” can produce the prediction “Bob read the book.” without memorizing that participant combination. Reading is a prediction, not a consequence of the receipt rule.

### Split protections

The SHA256 hash of `(predicate, agent, recipient, theme)` modulo 5 reserves partition 0 for compositional targets. Those combinations never appear in training, including context clauses. All raw inputs are unique across splits.

Full input templates record predicate order and adjective slots with word identities removed. Their SHA256 hashes modulo 10 assign train partitions 0–6, validation 7, ID test 8, and compositional test 9. Thus full templates differ across splits, while basic clause grammar and output rules remain shared.

ID test uses the same allowed role-combination partition as training; this does not mean every complete combination was observed. All tokens appear in training. The manifest records split hashes and seeds: **1729** for data, **2718** for training, and **31415** for evaluation.

### Shared output and metrics

Every system predicts `(continuation class, agent ID, theme ID)`. The domain dimensions are `[10, 66, 25]`, including null agent and theme IDs.

The Transformer predicts the three fields separately. LPLM predicts the class and assigns all participant probability to the graph-bound IDs. For scoring, every model mixes its joint distribution with `epsilon=1e-6` uniform probability over the full domain. This makes joint negative log-likelihood (NLL) finite and comparable in natural-log units. It does not replace missing or ambiguous statuses.

Exact accuracy requires all three fields to match. Binding accuracy requires both agent and theme to match. Autoregressive perplexity is not compared.

## 4. How measurements were taken

### Machine and runtime

The recorded machine was `arm64` with **48.0 GiB RAM**, platform `macOS-26.6-arm64-arm-64bit-Mach-O`, PyTorch **2.14.1**, and devices `['cpu', 'mps']`. `environment.json` records hardware, executable hash, Git HEAD, and dirty checkout state. The run used the existing checkout-built Lana executable; it did not claim a rebuild from that source state. `../requirements.txt` pins Python dependencies.

### Timing

Warm measurements use three warmups followed by 15 timed repetitions per condition. Tables report median, p95 (95th percentile), and standard deviation; JSON retains raw samples. GPU timing synchronizes before and after work. Resident-kernel GPU event timestamps are recorded separately when supported. Unavailable diagnostics receive no estimated values.

Warm timing excludes compilation and initialization. Cold worker/model costs are separate. End-to-end timing starts with raw text and ends with the generated continuation.

Lana timing includes Python interprocess communication, temporary request/response JSON, model loading into a fresh VM per request, preprocessing, graph construction, prediction, and text generation. The persistent worker does not retain mutable model state between requests. Transformer timing includes Python tokenization, tensor allocation, transfer, prediction return to CPU, and text generation.

Lana kernel timing uses native `now()` around 20 VM repetitions and excludes request transport. That wall clock has lower precision than Python's monotonic timer. Resident Transformer attention, feedforward, and block timing includes synchronized host dispatch but excludes token preparation and transfers. The kernels perform different mathematical work, so their timing ratios do not measure language ability.

### Memory and CPU use

Memory measurements sample resident set size (RSS) across the process tree every 2 ms. They run separately from timing to avoid interference from Python polling. They include the harness and worker, can miss short peaks, and can double count shared pages. Warm runs retain allocator caches and other loaded models.

These samples do not establish isolated model memory or exact device-wide peak memory. Parameter/count storage and graph tensor bytes are reported separately. CPU time sums process-tree CPU counters, subject to OS counter resolution. No energy or FLOP estimate is inferred.

### Scaling workloads

Each sweep varies one dimension:

| Dimension | Values |
| --- | --- |
| Actual input tokens | 16, 32, 64, 128, 256 |
| Event nodes | 100, 1K, 10K, 100K |
| Queries or sentences per batch | 1, 16, 128, 1024 |
| Graph degree | 1, 2, 8, 32, 128, 512 |
| Traversal depth | 1, 2, 4, 8 |

Graphs are chronological directed acyclic dependency graphs, with edges to later events. Degree reaches roughly half of all possible forward edges. Traversal tests whether a node is reachable within a bounded number of edges; it makes no additional semantic claim. Tensor query batches share a graph.

Text timing batches repeat a valid input to isolate batch overhead. They are not extra accuracy observations. A separate length test uses 128 seeded, varied continuations per length with the same output domain.

Training inputs reach at most 28 tokens. Transformer positions at lengths 32–256 are therefore untrained. The length test measures how frozen models handle longer inputs, not how models trained at each length compare.

## 5. Measured results

### Prediction

| Split (n=1000) | System | Exact accuracy | Binding accuracy | Joint NLL |
| --- | --- | --- | --- | --- |
| id_test | lplm_parsed | 0.749 | 1.000 | 0.5659 |
| id_test | lplm_oracle | 0.749 | 1.000 | 0.5659 |
| id_test | transformer | 0.732 | 0.999 | 0.6350 |
| id_test | frequency | 0.749 | 1.000 | 0.5659 |
| id_test | lplm_hybrid_mps | 0.749 | 1.000 | 0.5659 |
| id_test | transformer_mps | 0.732 | 0.999 | 0.6350 |
| compositional_test | lplm_parsed | 0.742 | 1.000 | 0.5725 |
| compositional_test | lplm_oracle | 0.742 | 1.000 | 0.5725 |
| compositional_test | transformer | 0.674 | 0.937 | 1.0618 |
| compositional_test | frequency | 0.742 | 1.000 | 0.5725 |
| compositional_test | lplm_hybrid_mps | 0.742 | 1.000 | 0.5725 |
| compositional_test | transformer_mps | 0.674 | 0.937 | 1.0618 |

### Training and sample efficiency

| System | Unique examples | Training seconds | Validation accuracy |
| --- | --- | --- | --- |
| LPLM | 100 | 0.030 | 0.781 |
| Transformer | 100 | 0.075 | 0.081 |
| LPLM | 1000 | 0.229 | 0.781 |
| Transformer | 1000 | 0.669 | 0.240 |
| LPLM | 10000 | 2.901 | 0.781 |
| Transformer | 10000 | 6.296 | 0.759 |

The full-data Transformer selected epoch 11 using validation accuracy, without test-set selection. Reported training cost includes all 20 epochs, including work after that checkpoint.

The Transformer reuses the same 10K examples for 20 epochs. Repeated exposures are not new data. LPLM makes one pass over each prefix. `training.json` records per-epoch validation and separate preparation, optimization, validation, and total fit times. LPLM fit excludes validation. Prefix runs use fixed settings, without test-based selection. These are measured budgets, not tuned or equal-parameter comparisons.

| System | Validation threshold | Smallest measured unique n | Seconds |
| --- | --- | --- | --- |
| LPLM | 0.5 | 100 | 0.030 |
| LPLM | 0.65 | 100 | 0.030 |
| LPLM | 0.7 | 100 | 0.030 |
| Transformer | 0.5 | 10000 | 6.296 |
| Transformer | 0.65 | 10000 | 6.296 |
| Transformer | 0.7 | 10000 | 6.296 |

### Matched training-time budget

| System | Budget seconds | Measured training seconds | ID accuracy | Compositional accuracy |
| --- | --- | --- | --- | --- |
| LPLM | 2.901 | 2.901 | 0.749 | 0.742 |
| Transformer | 2.901 | 2.903 | 0.733 | 0.673 |

The time-budget Transformer starts from scratch on the same 10K training pool. It checks the LPLM fit-time limit between minibatches, so one minibatch can overrun it. Both budgets include preparation and exclude validation and model construction. This is one elapsed-time control, not a hyperparameter search.

### Raw-text end-to-end latency, batch 1

| System | Device | Median ms | p95 ms | SD ms | Sentences/s | Sampled RSS MiB |
| --- | --- | --- | --- | --- | --- | --- |
| LPLM parsed | cpu | 1.156 | 1.722 | 0.216 | 864.8 | 1285.0 |
| LPLM oracle | cpu | 1.155 | 1.234 | 0.058 | 866.1 | 1285.0 |
| Lexical frequency | cpu | 0.004 | 0.012 | 0.003 | 224265.5 | 1285.0 |
| Transformer | cpu | 0.160 | 0.264 | 0.039 | 6235.4 | 1285.0 |
| Transformer | mps | 2.341 | 2.657 | 0.310 | 427.1 | 1287.9 |
| LPLM hybrid | mps | 4.067 | 4.333 | 0.413 | 245.9 | 1287.9 |

Cold measurements use five fresh instances; medians and variation appear below. Lana compilation took 0.137 s and dataset preparation took 0.825 s. `latency.json` retains raw cold samples. These paths exclude Python dependency imports and cover different startup work, so they are not matched cold-process startup benchmarks.

| Cold path (five fresh instances) | Device | Median ms | p95 ms | SD ms |
| --- | --- | --- | --- | --- |
| LPLM worker/checkpoint | cpu | 7.670 | 9.799 | 1.094 |
| Transformer checkpoint/device | cpu | 3.173 | 3.655 | 0.234 |
| Transformer checkpoint/device | mps | 218.178 | 223.238 | 3.256 |

The lexical baseline fit took 0.0089 s on the same 10K rows.

LPLM stores 80 count cells across 8 contexts, with 72 free categorical parameters. Its serialized model is 493 bytes. The Transformer stores 253,332 bytes of trainable fp32 parameters, excluding gradients, optimizer state, and runtime memory.

### Fresh-process memory control (128 raw-text examples, five requests)

| System | Device | Harness RSS MiB | Sampled tree peak MiB | Sampled peak above harness MiB | MPS sampled allocation MiB |
| --- | --- | --- | --- | --- | --- |
| lplm | cpu | 195.9 | 238.0 | 42.2 | n/a |
| lplm | mps | 195.4 | 390.5 | 195.1 | 0.03 |
| transformer | cpu | 195.4 | 218.7 | 23.3 | n/a |
| transformer | mps | 196.6 | 376.3 | 179.7 | 6.69 |

Each row uses a fresh Python process with the same PyTorch and measurement imports. JSON separately records the OS high-water RSS for that process. The combined Python/Lana peak and MPS allocations are sampled and may miss short-lived allocations. MPS driver allocation includes caches and is recorded separately from managed tensor memory. This removes cross-model residency but does not establish a device-wide peak.

### Computational kernels

| System | Operation | Device | Median ms | p95 ms |
| --- | --- | --- | --- | --- |
| Lana | construct | cpu | 0.24905 | 0.25211 |
| Lana | traverse | cpu | 0.04574 | 0.04699 |
| Lana | match | cpu | 0.21696 | 0.25873 |
| Lana | bind | cpu | 0.01830 | 0.01951 |
| Lana | infer | cpu | 0.24151 | 0.25232 |
| Transformer | attention | cpu | 0.11638 | 0.18684 |
| Transformer | feedforward | cpu | 0.02021 | 0.03529 |
| Transformer | block | cpu | 0.15113 | 0.30797 |
| Transformer | attention | mps | 0.77063 | 1.10710 |
| Transformer | feedforward | mps | 0.59671 | 0.79129 |
| Transformer | block | mps | 1.09413 | 1.47909 |

GPU timestamp medians for resident Transformer kernels:

| Operation | Device | GPU event median ms | Host-synchronized median ms |
| --- | --- | --- | --- |
| attention | mps | 0.41054 | 0.77063 |
| feedforward | mps | 0.39196 | 0.59671 |
| block | mps | 0.81633 | 1.09413 |

Lana uses one graph parsed from 32 tokens. The Transformer uses batch 1 with 32 input tokens plus CLS. These timings cover different operations.

### Independent scaling sweeps

| Dimension | Value | System | Device | Median ms | p95 ms | Units/s |
| --- | --- | --- | --- | --- | --- | --- |
| sentence_length | 16 | LPLM parsed | cpu | 1.044 | 1.233 | 958.1 |
| sentence_length | 16 | Transformer | cpu | 0.192 | 0.457 | 5214.0 |
| sentence_length | 16 | Transformer | mps | 2.540 | 2.825 | 393.7 |
| sentence_length | 32 | LPLM parsed | cpu | 1.437 | 5.243 | 696.0 |
| sentence_length | 32 | Transformer | cpu | 0.183 | 0.203 | 5450.8 |
| sentence_length | 32 | Transformer | mps | 1.844 | 2.630 | 542.4 |
| sentence_length | 64 | LPLM parsed | cpu | 2.400 | 2.535 | 416.7 |
| sentence_length | 64 | Transformer | cpu | 0.213 | 0.246 | 4699.4 |
| sentence_length | 64 | Transformer | mps | 2.194 | 3.601 | 455.8 |
| sentence_length | 128 | LPLM parsed | cpu | 6.262 | 6.519 | 159.7 |
| sentence_length | 128 | Transformer | cpu | 0.459 | 0.554 | 2180.6 |
| sentence_length | 128 | Transformer | mps | 1.808 | 3.347 | 553.3 |
| sentence_length | 256 | LPLM parsed | cpu | 19.363 | 20.537 | 51.6 |
| sentence_length | 256 | Transformer | cpu | 0.840 | 0.958 | 1191.2 |
| sentence_length | 256 | Transformer | mps | 2.420 | 2.959 | 413.2 |
| text_batch | 1 | LPLM parsed | cpu | 1.395 | 1.591 | 716.8 |
| text_batch | 1 | LPLM hybrid | mps | 4.315 | 4.703 | 231.8 |
| text_batch | 1 | Transformer | cpu | 0.202 | 0.371 | 4943.3 |
| text_batch | 1 | Transformer | mps | 2.639 | 2.877 | 378.9 |
| text_batch | 16 | LPLM parsed | cpu | 11.138 | 11.522 | 1436.6 |
| text_batch | 16 | LPLM hybrid | mps | 23.033 | 23.575 | 694.7 |
| text_batch | 16 | Transformer | cpu | 0.960 | 1.098 | 16662.3 |
| text_batch | 16 | Transformer | mps | 2.236 | 3.295 | 7154.4 |
| text_batch | 128 | LPLM parsed | cpu | 94.373 | 98.753 | 1356.3 |
| text_batch | 128 | LPLM hybrid | mps | 184.805 | 207.799 | 692.6 |
| text_batch | 128 | Transformer | cpu | 3.539 | 3.906 | 36173.1 |
| text_batch | 128 | Transformer | mps | 3.790 | 6.823 | 33774.9 |
| text_batch | 1024 | LPLM parsed | cpu | 896.378 | 902.442 | 1142.4 |
| text_batch | 1024 | LPLM hybrid | mps | 2280.038 | 2352.146 | 449.1 |
| text_batch | 1024 | Transformer | cpu | 23.045 | 23.482 | 44434.2 |
| text_batch | 1024 | Transformer | mps | 13.428 | 16.746 | 76258.6 |
| nodes | 100 | tensor relational | cpu | 0.080 | 0.106 | 199585.9 |
| nodes | 100 | tensor relational | mps | 1.767 | 3.877 | 9054.0 |
| lana_nodes | 100 | Lana traversal | cpu | 1.849 | 2.003 | 540.9 |
| nodes | 1000 | tensor relational | cpu | 0.153 | 0.238 | 104746.3 |
| nodes | 1000 | tensor relational | mps | 1.807 | 2.017 | 8852.8 |
| lana_nodes | 1000 | Lana traversal | cpu | 13.299 | 13.836 | 75.2 |
| nodes | 10000 | tensor relational | cpu | 0.598 | 0.684 | 26754.0 |
| nodes | 10000 | tensor relational | mps | 3.341 | 5.942 | 4788.8 |
| lana_nodes | 10000 | Lana traversal | cpu | 135.886 | 138.116 | 7.4 |
| nodes | 100000 | tensor relational | cpu | 2.743 | 2.974 | 5833.7 |
| nodes | 100000 | tensor relational | mps | 6.438 | 8.172 | 2485.3 |
| lana_nodes | 100000 | Lana traversal | cpu | 1553.866 | 1588.298 | 0.6 |
| graph_batch | 1 | tensor relational | cpu | 0.039 | 0.055 | 25778.5 |
| graph_batch | 1 | tensor relational | mps | 1.154 | 1.796 | 866.4 |
| graph_batch | 16 | tensor relational | cpu | 0.154 | 0.276 | 103867.8 |
| graph_batch | 16 | tensor relational | mps | 1.650 | 1.881 | 9696.2 |
| graph_batch | 128 | tensor relational | cpu | 0.440 | 0.504 | 290771.0 |
| graph_batch | 128 | tensor relational | mps | 2.829 | 3.178 | 45243.0 |
| graph_batch | 1024 | tensor relational | cpu | 1.992 | 2.152 | 514131.3 |
| graph_batch | 1024 | tensor relational | mps | 5.683 | 8.494 | 180172.0 |
| degree | 1 | tensor relational | cpu | 0.118 | 0.215 | 135306.6 |
| degree | 1 | tensor relational | mps | 1.135 | 4.369 | 14102.6 |
| degree | 2 | tensor relational | cpu | 0.158 | 0.234 | 101560.2 |
| degree | 2 | tensor relational | mps | 1.108 | 2.382 | 14438.8 |
| degree | 8 | tensor relational | cpu | 0.254 | 0.322 | 63074.8 |
| degree | 8 | tensor relational | mps | 1.760 | 4.824 | 9090.9 |
| degree | 32 | tensor relational | cpu | 0.624 | 0.760 | 25637.6 |
| degree | 32 | tensor relational | mps | 3.077 | 7.290 | 5200.6 |
| degree | 128 | tensor relational | cpu | 1.514 | 1.838 | 10566.9 |
| degree | 128 | tensor relational | mps | 5.064 | 10.340 | 3159.7 |
| degree | 512 | tensor relational | cpu | 4.579 | 4.893 | 3494.1 |
| degree | 512 | tensor relational | mps | 8.975 | 10.462 | 1782.6 |
| depth | 1 | tensor relational | cpu | 0.113 | 0.195 | 141802.5 |
| depth | 1 | tensor relational | mps | 1.250 | 3.734 | 12800.4 |
| depth | 2 | tensor relational | cpu | 0.214 | 0.311 | 74766.4 |
| depth | 2 | tensor relational | mps | 1.844 | 2.810 | 8674.8 |
| depth | 4 | tensor relational | cpu | 0.406 | 0.560 | 39396.7 |
| depth | 4 | tensor relational | mps | 1.883 | 4.114 | 8498.2 |
| depth | 8 | tensor relational | cpu | 0.581 | 0.802 | 27534.7 |
| depth | 8 | tensor relational | mps | 2.429 | 3.015 | 6586.3 |

Tensor timings include transfer, allocation, and result return. `scaling.json` separately records resident execution and transfer-only round trips. Lana graph-size rows include JSON ingestion and one traversal query; tensor rows use batch 16. Compare CPU and GPU tensor rows to assess crossover.

### Frozen-model accuracy by actual sentence length (128 new examples each)

| Input tokens | LPLM exact accuracy | LPLM binding accuracy | Transformer exact accuracy | Transformer binding accuracy |
| --- | --- | --- | --- | --- |
| 16 | 0.773 | 1.000 | 0.758 | 1.000 |
| 32 | 0.688 | 1.000 | 0.000 | 0.008 |
| 64 | 0.750 | 1.000 | 0.000 | 0.000 |
| 128 | 0.781 | 1.000 | 0.000 | 0.000 |
| 256 | 0.766 | 1.000 | 0.000 | 0.000 |

The Transformer learned positions only at shorter training lengths. Its failure here does not establish how a model trained on 256-token inputs would perform. LPLM has an explicit variable-length grammar. Data generation and target sampling use the independent evaluation seed.

### Observed CPU/GPU crossover (transfer-inclusive)

| Sweep | Value | GPU | CPU/GPU median ratio | Observed winner |
| --- | --- | --- | --- | --- |
| nodes | 100 | mps | 0.05 | CPU faster |
| nodes | 1000 | mps | 0.08 | CPU faster |
| nodes | 10000 | mps | 0.18 | CPU faster |
| nodes | 100000 | mps | 0.43 | CPU faster |
| graph_batch | 1 | mps | 0.03 | CPU faster |
| graph_batch | 16 | mps | 0.09 | CPU faster |
| graph_batch | 128 | mps | 0.16 | CPU faster |
| graph_batch | 1024 | mps | 0.35 | CPU faster |
| degree | 1 | mps | 0.10 | CPU faster |
| degree | 2 | mps | 0.14 | CPU faster |
| degree | 8 | mps | 0.14 | CPU faster |
| degree | 32 | mps | 0.20 | CPU faster |
| degree | 128 | mps | 0.30 | CPU faster |
| degree | 512 | mps | 0.51 | CPU faster |
| depth | 1 | mps | 0.09 | CPU faster |
| depth | 2 | mps | 0.12 | CPU faster |
| depth | 4 | mps | 0.22 | CPU faster |
| depth | 8 | mps | 0.24 | CPU faster |

### Figures

![Raw text to sentence; actual token length.](latency_length.png)

![Throughput with batch size; same raw-text task.](throughput_batch.png)

![Sampled harness + process-tree RSS, with warm caches; not isolated device peak.](memory_nodes.png)

![Validation accuracy versus training time excluding validation; labels show unique sample counts.](accuracy_cost.png)

![Batched reachability including transfer and synchronization, not full language inference.](cpu_gpu_nodes.png)

## 6. Limits and failure cases

The lexical baseline matches LPLM's accuracy and NLL using the same predictive counts. This task therefore does not require multi-hop graph inference for prediction. The graphs and receipt rule run, but the rule does not choose continuation probabilities.

LPLM receives a hand-written grammar and role mappings. It copies participants by design; the Transformer must learn their bindings. This comparison does not establish superiority on unrestricted language.

The 0.75/0.25 sampling rule makes perfect expected event prediction impossible. Each input has one sampled target, so accuracy varies with sampling. This run has no multi-seed training confidence intervals or energy measurements. Reported timing variation is not a confidence interval.

Unsupported language includes pronouns, passive voice, negation, and new vocabulary. Duplicate role edges yield ambiguous bindings; absent required edges yield missing bindings. Invalid graph IDs fail assertions. The implementation does not silently invent defaults.

Before timing, GPU results were checked against independent NumPy reachability and CPU predictions. Portable tensor operations implement CUDA support, but CUDA hardware was not tested on this Apple machine. Synchronized wall timing includes host-observed GPU cost; resident-kernel GPU event times are recorded separately.

The VM graph uses scalar arrays and linear label lookup. Matching and inference scan edges for each event. Longer or denser graphs can expose these costs. GPU graph batches use int32 edge tensors with explicit copies.

Memory sampling can miss peaks and includes caches, shared pages, and harness costs. Parameter storage is exact; these measurements do not justify a general runtime-memory ratio between architectures.

Only one small Transformer configuration and fixed training schedule were tested. The results do not establish optimal budgets or performance across architectures and hardware.

## 7. What the results support

LPLM and the lexical baseline have identical compositional accuracy and NLL. LPLM binds participants correctly in 100.0% of compositional examples; the Transformer reaches 93.7%.

Explicit grammar and role copying help on this task. The lexical baseline's matching result means the benefit cannot be attributed specifically to graphs or symbolic inference. LPLM uses less measured training time, but its worker and serialization costs contribute to slower raw-text inference. A general claim that predicate language modeling beats dense Transformers is not established.

CPU beats MPS for relational reachability in every measured sweep, including resident execution. GPU allocation, transfer, and synchronization costs are not recovered in these workloads, so H2 remains unsupported. The full hybrid LPLM path is slower than CPU LPLM at every measured text batch size; it also pays for two bridge calls, graph validation, and transfers.

The Transformer benefits from MPS at text batch 1024. That result belongs to the separate text-batch test and does not establish an LPLM GPU crossover.

## 8. Proposed follow-up

The original recommendation was to make continuation depend on a role-preserving rule across at least two events, with distractor paths that fail the rule. Keep the output domain and split protections. Add an LPLM version with inference disabled and lexical baselines. Use several data and training seeds, and compare tuned one-block models within explicit time budgets.

That would test whether graph inference adds value beyond copying. A resident Lana model API and isolated process/device peak-memory measurements would provide separate performance controls. They must not hide the current interprocess communication costs.

## Reproduce the experiment

Follow [the README](../README.md) to set up the environment. From `experiments/lplm`, run:

```sh
./run.sh
```

The command builds local bytecode, regenerates data, runs tests, trains every prefix, evaluates held-out sets, runs benchmarks, and recreates this report and five PNG figures. `report.py` generates the report; rerunning it overwrites this prose rewrite.

Files in this `results/` directory retain the evidence:

| Files | Contents |
| --- | --- |
| `*.json` | Raw timings, metrics, and run metadata |
| `tests.txt` | Recorded test outcomes |
| `examples.json` | Predictions, probabilities, and rule derivations |
| `lplm_model.json`, `transformer.pt` | Model checkpoints |
