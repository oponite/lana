# LPLM Experiment 2 — Relational Necessity

Five independent data/training seeds: [101, 211, 307, 401, 503]. CPU only. Baseline selection uses mean validation exact accuracy: **Positional**. No test labels select checkpoints, slots, hyperparameters, or comparator.

## Observed answer

Parsed LPLM compositional exact accuracy is **100.00%**; positional accuracy is **100.00%**; lexical accuracy is **41.67%**. Role labels affect this LPLM, but these restricted-grammar results do not establish that a predicate graph is necessary. The positional model learns the sufficient copy positions from the same supervision.

## Design and controls

Each seed has {'train': 4096, 'validation': 4096, 'role': 4096, 'compositional': 3072, 'depth_1': 256, 'depth_2': 256, 'depth_4': 256, 'depth_8': 256, 'surface_probe': 32}. Role sensitivity has 2,048 matched pairs per seed (4,096 sentences); compositional testing has 1,536 pairs (3,072 sentences). The output is the complete tuple (predicate class, agent ID, theme ID), in the existing [10,66,25] domain. READ and INSPECT have no other required roles in this experiment. GIVE→READ and SHOW→INSPECT are deterministic synthetic continuation laws learned from labels, not logical entailments.

Sixteen names and eight objects are sampled from the existing lexicon for each seed. Rotating each name through every permitted circular offset gives exactly balanced agent, recipient, object and predicate frequencies. Every pair has identical token multiplicities, including distractors, but different correct agents. Names and objects are balanced conditional on predicate and surface position; no frequency-only predictor can get both swapped members right. Role and validation splits reuse training-domain combinations with new full templates. Compositional targets use reserved circular distances 4/5/6, absent in either direction anywhere in training; train-domain distances are 1/2/3/7. Both directions of every pair remain in one partition.

Full abstract templates are disjoint: train SLEEP/RAIN/SLEEP/RAIN; validation RAIN/SLEEP/RAIN/SLEEP; role SLEEP/SLEEP/RAIN/RAIN; compositional RAIN/RAIN/SLEEP/SLEEP, each followed by GIVE or SHOW with optional red modifier. All use the same numbers of each primitive and the same lengths; test positions are within trained Transformer positions. This tests held-out context ordering and entity combinations, not unseen primitive grammar. audit() checks uniqueness, disjointness, marginal balancing, familiar vocabulary, and held-out combinations. Data, graphs and hashes are saved in data/ and manifest.json.

The lexical comparator is multinomial Naive Bayes over unordered token counts with three categorical heads (add-one smoothing). The positional comparator learns last-clause verb-conditioned absolute and end-relative copy slots by training-label agreement and learns predicate frequencies with alpha=0.5. It receives no graphs or semantic roles. Its last-event prior is shared with the existing LPLM; it is an intentionally strong minimal statistical comparator, not a general parser. The Transformer is the existing randomly initialized single block, d=64, four heads, FF=128, three output heads; AdamW lr=.003, batch 128, four CPU threads. It runs 20 epochs with earliest-best validation checkpoint selection. Each seed initializes weights and batch ordering independently. All five configurations see identical training and evaluation rows for continuation prediction.

The full LPLM reuses the existing Lana parser, trainer, graph matching, binding, substitution, context selection and generation. It learns continuation counts conditional on predicate and modifier, copies recipient/theme from the last event, and separately derives declared GIVE receipt facts. That receipt rule does not choose continuation predictions. No language semantics, VM, compiler, old source files, or old results were changed. Experiment-specific dispatch is model.lana.

Explicit parsing is an architectural choice that can remove work from prediction. A useful architecture does not have to learn every operation from scratch. Here parsing identifies the recipient; the continuation mechanism separately chooses that recipient as the next agent. The experiment evaluates the resulting behavior and cost. Calling these operations fixed identifies where the behavior comes from; it does not disqualify the design. A positional tie limits the demonstrated graph-specific advantage on this grammar, and does not settle novelty or usefulness in other settings.

Ablation independently exchanges agent/recipient role labels per GIVE/SHOW event using SHA256(seed,text,event index) fair bits, without using targets. Nodes, node order, event order, edge endpoints, edge count, unlabelled topology, and per-event role-label multisets stay identical. This is stochastic loss of role information; it intentionally leaves about half of roles intact. The ablated learner is retrained on corrupted training graphs with the same examples, label budget, alpha and update procedure; evaluation applies independent per-input corruption. Full-trained inference-time corruption is a separate condition. Role selection is supplied by the architecture, so retraining the frequency table cannot repair corrupted bindings. This intervention tests the binding mechanism; it does not test whether that mechanism was learned. Graph node order retains an unused side channel: this implementation reads explicit role labels rather than inferring roles from insertion order.

Oracle predictions bypass parsing and use independently generated input-only graphs. Parsed predictions run the real Lana parser. Passive and prepositional dative probes (32/seed) are retained and counted as failures where unsupported; their oracle results are shown separately. Unsupported Transformer vocabulary is an explicit failed prediction because the reused encoder has no unknown-token representation. No raw-text model sees oracle graphs, events, flips, answers, or targets during prediction.

## Continuation accuracy and likelihood

Mean ± sample SD over five seeds. Accuracies are percentages; joint NLL is in nats. Every complete-tuple distribution is mixed with epsilon=1e-6 uniform mass over the same output domain. LPLM/positional binding distributions are point masses, Transformer heads and lexical heads are factored. Unsupported outputs receive zero pre-mixture mass and count as wrong. These are tuple likelihoods, not language perplexities.

| Split | Model | Exact % | Binding % | Both pair members % | Correct agent change % | Incorrectly unchanged % | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| role | Lexical | 50.000 ± 0.000 | 50.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 100.000 ± 0.000 | 1.723 ± 0.000 |
| role | Positional | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.002 ± 0.000 |
| role | Transformer | 99.448 ± 0.858 | 99.448 ± 0.858 | 99.316 ± 0.967 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.052 ± 0.039 |
| role | LPLM full | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.000 |
| role | LPLM ablated | 49.873 ± 1.333 | 49.873 ± 1.333 | 25.342 ± 1.238 | 25.342 ± 1.238 | 49.062 ± 1.232 | 11.795 ± 0.314 |
| role | LPLM oracle | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.000 |
| role | LPLM perturbed | 49.873 ± 1.333 | 49.873 ± 1.333 | 25.342 ± 1.238 | 25.342 ± 1.238 | 49.062 ± 1.232 | 11.795 ± 0.314 |
| role | Ablated oracle | 49.873 ± 1.333 | 49.873 ± 1.333 | 25.342 ± 1.238 | 25.342 ± 1.238 | 49.062 ± 1.232 | 11.795 ± 0.314 |
| compositional | Lexical | 41.667 ± 0.000 | 41.667 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 100.000 ± 0.000 | 5.438 ± 0.000 |
| compositional | Positional | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.002 ± 0.000 |
| compositional | Transformer | 97.702 ± 3.096 | 97.702 ± 3.096 | 95.820 ± 5.448 | 95.820 ± 5.448 | 0.417 ± 0.932 | 0.139 ± 0.126 |
| compositional | LPLM full | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.000 |
| compositional | LPLM ablated | 49.622 ± 0.522 | 49.622 ± 0.522 | 24.505 ± 0.398 | 24.505 ± 0.398 | 50.234 ± 0.864 | 11.854 ± 0.123 |
| compositional | LPLM oracle | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 100.000 ± 0.000 | 0.000 ± 0.000 | 0.004 ± 0.000 |
| compositional | LPLM perturbed | 49.622 ± 0.522 | 49.622 ± 0.522 | 24.505 ± 0.398 | 24.505 ± 0.398 | 50.234 ± 0.864 | 11.854 ± 0.123 |
| compositional | Ablated oracle | 49.622 ± 0.522 | 49.622 ± 0.522 | 24.505 ± 0.398 | 24.505 ± 0.398 | 50.234 ± 0.864 | 11.854 ± 0.123 |

## Paired effects

Two-sided 95% Student t intervals over five independent seed-level paired differences (df=4). Examples within a seed are not treated as independent replicates. Baseline is fixed using validation mean; all comparator effects are shown so selection is inspectable. Intervals are conditional on this synthetic generator and five seeds, with no multiple-comparison adjustment.

| Split | Full minus comparator | Mean percentage points | SD | 95% CI |
| --- | --- | ---: | ---: | --- |
| role | Lexical | 50.000 | 0.000 | [50.000, 50.000] |
| role | Positional | 0.000 | 0.000 | [0.000, 0.000] |
| role | Transformer | 0.552 | 0.858 | [-0.513, 1.617] |
| role | LPLM ablated | 50.127 | 1.333 | [48.472, 51.782] |
| compositional | Lexical | 58.333 | 0.000 | [58.333, 58.333] |
| compositional | Positional | 0.000 | 0.000 | [0.000, 0.000] |
| compositional | Transformer | 2.298 | 3.096 | [-1.546, 6.142] |
| compositional | LPLM ablated | 50.378 | 0.522 | [49.729, 51.026] |

Primary ΔA = full − strongest validation-selected non-graph baseline: **0.000 percentage points**, paired 95% CI [0.000, 0.000]. ΔA_graph = full − retrained ablated: **50.378 points**, CI [49.729, 51.026].

## Per-seed continuation results

| Seed | Model | Role exact % | Role member 0 % | Role member 1 % | Compositional exact % | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 101 | Lexical | 50.000 | 0.000 | 100.000 | 41.667 | 5.4376 |
| 101 | Positional | 100.000 | 100.000 | 100.000 | 100.000 | 0.0022 |
| 101 | Transformer | 100.000 | 100.000 | 100.000 | 93.132 | 0.3115 |
| 101 | LPLM full | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 101 | LPLM ablated | 48.096 | 48.682 | 47.510 | 49.479 | 11.8880 |
| 101 | LPLM oracle | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 101 | LPLM perturbed | 48.096 | 48.682 | 47.510 | 49.479 | 11.8880 |
| 101 | Ablated oracle | 48.096 | 48.682 | 47.510 | 49.479 | 11.8880 |
| 211 | Lexical | 50.000 | 0.000 | 100.000 | 41.667 | 5.4376 |
| 211 | Positional | 100.000 | 100.000 | 100.000 | 100.000 | 0.0022 |
| 211 | Transformer | 98.047 | 98.047 | 98.047 | 95.833 | 0.2379 |
| 211 | LPLM full | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 211 | LPLM ablated | 48.804 | 48.682 | 48.926 | 49.512 | 11.8804 |
| 211 | LPLM oracle | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 211 | LPLM perturbed | 48.804 | 48.682 | 48.926 | 49.512 | 11.8804 |
| 211 | Ablated oracle | 48.804 | 48.682 | 48.926 | 49.512 | 11.8804 |
| 307 | Lexical | 50.000 | 0.000 | 100.000 | 41.667 | 5.4376 |
| 307 | Positional | 100.000 | 100.000 | 100.000 | 100.000 | 0.0022 |
| 307 | Transformer | 99.194 | 99.170 | 99.219 | 100.000 | 0.0490 |
| 307 | LPLM full | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 307 | LPLM ablated | 50.635 | 51.270 | 50.000 | 49.967 | 11.7732 |
| 307 | LPLM oracle | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 307 | LPLM perturbed | 50.635 | 51.270 | 50.000 | 49.967 | 11.7732 |
| 307 | Ablated oracle | 50.635 | 51.270 | 50.000 | 49.967 | 11.7732 |
| 401 | Lexical | 50.000 | 0.000 | 100.000 | 41.667 | 5.4376 |
| 401 | Positional | 100.000 | 100.000 | 100.000 | 100.000 | 0.0022 |
| 401 | Transformer | 100.000 | 100.000 | 100.000 | 99.544 | 0.0458 |
| 401 | LPLM full | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 401 | LPLM ablated | 51.074 | 51.758 | 50.391 | 48.893 | 12.0258 |
| 401 | LPLM oracle | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 401 | LPLM perturbed | 51.074 | 51.758 | 50.391 | 48.893 | 12.0258 |
| 401 | Ablated oracle | 51.074 | 51.758 | 50.391 | 48.893 | 12.0258 |
| 503 | Lexical | 50.000 | 0.000 | 100.000 | 41.667 | 5.4376 |
| 503 | Positional | 100.000 | 100.000 | 100.000 | 100.000 | 0.0022 |
| 503 | Transformer | 100.000 | 100.000 | 100.000 | 100.000 | 0.0532 |
| 503 | LPLM full | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 503 | LPLM ablated | 50.757 | 50.635 | 50.879 | 50.260 | 11.7042 |
| 503 | LPLM oracle | 100.000 | 100.000 | 100.000 | 100.000 | 0.0044 |
| 503 | LPLM perturbed | 50.757 | 50.635 | 50.879 | 50.260 | 11.7042 |
| 503 | Ablated oracle | 50.757 | 50.635 | 50.879 | 50.260 | 11.7042 |

## Multi-hop: two separate objectives

Each depth has 256 new examples/seed, a simple GIVE chain on one object, an irrelevant SHOW on the same object, and a GIVE on a different object. Clauses are shuffled so the answer is not necessarily in the last clause. Query: starting at A, follow exactly d uniquely matching GIVE(agent=current, recipient=next, theme=X) events; who is reached? At depth one this is who received X from A. At greater depths it is an explicit bounded event-path question, not ownership, causation, transitive receipt from A, or a predicted future. A typed join requires predicate, agent identity and theme at every step, rejects branching/missing matches and event reuse, and retains supporting edge IDs. Negative tests include wrong predicate, wrong theme, branching and cycles. Paths ignore text order by the declared query meaning; no chronology claim is made.

The query routine is new experiment-specific orchestration of existing graph.match; it is deterministic and not trained. Raw baselines have no separately trained query decoder, so query comparisons are only full/ablated/oracle diagnostics. Their continuation-agent score is not mislabeled as query accuracy. The shared probabilistic task instead predicts READ by the terminal chain recipient and the chain theme; all frozen models see the same contexts. Training only supervises last-event continuation, so this is an out-of-distribution depth stress test and cannot establish matched-training superiority. In particular, the existing LPLM has no learned chain-composition prediction rule.

| Depth | Model | Continuation exact % | Binding % | Typed query % (separate task) | Query median ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Lexical | 7.969 ± 1.425 | 7.969 ± 1.425 | N/A | N/A |
| 1 | Positional | 36.406 ± 4.674 | 36.406 ± 4.674 | N/A | N/A |
| 1 | Transformer | 26.328 ± 10.728 | 32.266 ± 4.797 | N/A | N/A |
| 1 | LPLM full | 36.406 ± 4.674 | 36.406 ± 4.674 | 100.000 ± 0.000 | 0.986 ± 0.040 |
| 1 | LPLM ablated | 18.125 ± 2.464 | 18.125 ± 2.464 | 50.234 ± 2.041 | 1.149 ± 0.226 |
| 1 | LPLM oracle | 36.406 ± 4.674 | 36.406 ± 4.674 | 100.000 ± 0.000 | 1.043 ± 0.112 |
| 1 | LPLM perturbed | 18.125 ± 2.464 | 18.125 ± 2.464 | 50.234 ± 2.041 | 1.014 ± 0.096 |
| 1 | Ablated oracle | 18.125 ± 2.464 | 18.125 ± 2.464 | 50.234 ± 2.041 | 1.030 ± 0.067 |
| 2 | Lexical | 8.203 ± 0.618 | 8.203 ± 0.618 | N/A | N/A |
| 2 | Positional | 25.078 ± 4.362 | 25.078 ± 4.362 | N/A | N/A |
| 2 | Transformer | 14.688 ± 5.745 | 21.172 ± 4.457 | N/A | N/A |
| 2 | LPLM full | 25.078 ± 4.362 | 25.078 ± 4.362 | 100.000 ± 0.000 | 1.081 ± 0.040 |
| 2 | LPLM ablated | 12.031 ± 3.261 | 12.031 ± 3.261 | 23.125 ± 1.011 | 1.257 ± 0.161 |
| 2 | LPLM oracle | 25.078 ± 4.362 | 25.078 ± 4.362 | 100.000 ± 0.000 | 1.135 ± 0.128 |
| 2 | LPLM perturbed | 12.031 ± 3.261 | 12.031 ± 3.261 | 23.125 ± 1.011 | 1.137 ± 0.094 |
| 2 | Ablated oracle | 12.031 ± 3.261 | 12.031 ± 3.261 | 23.125 ± 1.011 | 1.150 ± 0.066 |
| 4 | Lexical | 5.625 ± 1.019 | 5.625 ± 1.019 | N/A | N/A |
| 4 | Positional | 16.562 ± 2.337 | 16.562 ± 2.337 | N/A | N/A |
| 4 | Transformer | 9.844 ± 5.043 | 13.203 ± 3.487 | N/A | N/A |
| 4 | LPLM full | 16.562 ± 2.337 | 16.562 ± 2.337 | 100.000 ± 0.000 | 1.419 ± 0.070 |
| 4 | LPLM ablated | 8.906 ± 1.217 | 8.906 ± 1.217 | 5.391 ± 1.689 | 1.649 ± 0.245 |
| 4 | LPLM oracle | 16.562 ± 2.337 | 16.562 ± 2.337 | 100.000 ± 0.000 | 1.474 ± 0.116 |
| 4 | LPLM perturbed | 8.906 ± 1.217 | 8.906 ± 1.217 | 5.391 ± 1.689 | 1.497 ± 0.079 |
| 4 | Ablated oracle | 8.906 ± 1.217 | 8.906 ± 1.217 | 5.391 ± 1.689 | 1.471 ± 0.033 |
| 8 | Lexical | 0.000 ± 0.000 | 0.000 ± 0.000 | N/A | N/A |
| 8 | Positional | 10.547 ± 1.487 | 10.547 ± 1.487 | N/A | N/A |
| 8 | Transformer | 6.875 ± 2.168 | 8.203 ± 1.873 | N/A | N/A |
| 8 | LPLM full | 10.547 ± 1.487 | 10.547 ± 1.487 | 100.000 ± 0.000 | 2.293 ± 0.094 |
| 8 | LPLM ablated | 5.625 ± 1.284 | 5.625 ± 1.284 | 0.469 ± 0.509 | 2.637 ± 0.308 |
| 8 | LPLM oracle | 10.547 ± 1.487 | 10.547 ± 1.487 | 100.000 ± 0.000 | 2.176 ± 0.123 |
| 8 | LPLM perturbed | 5.625 ± 1.284 | 5.625 ± 1.284 | 0.469 ± 0.509 | 2.549 ± 0.210 |
| 8 | Ablated oracle | 5.625 ± 1.284 | 5.625 ± 1.284 | 0.469 ± 0.509 | 2.394 ± 0.069 |

## Parser diagnostics

| Model | Alternative-surface exact % (all 32 probes/seed) |
| --- | ---: |
| Lexical | 0.000 ± 0.000 |
| Positional | 0.000 ± 0.000 |
| Transformer | 0.000 ± 0.000 |
| LPLM full | 0.000 ± 0.000 |
| LPLM ablated | 0.000 ± 0.000 |
| LPLM oracle | 100.000 ± 0.000 |
| LPLM perturbed | 0.000 ± 0.000 |
| Ablated oracle | 50.000 ± 15.934 |

Supported active-form parsed/oracle equality and the unsupported-versus-oracle probe gap isolate the parser boundary. Alternative surface failures are not excluded from a hidden supported-only denominator. These probes are reported as their own stratum; they are not silently mixed into the primary role/compositional populations.

## CPU cost and memory

Host: macOS-26.6-arm64-arm-64bit-Mach-O; Python 3.13.15; PyTorch 2.14.1; four Torch threads. Each seed/model trains in a fresh process. Training wall time includes validation for the Transformer and sampled RSS instrumentation for all models. Constructors and Lana compilation are excluded and not called training time. Warm batch-1 inference includes tokenization/parsing, IPC, JSON/model ingress, graph operations or neural evaluation, tuple scoring preparation, and continuation rendering. Oracle rows exclude parsing. Three warmups and 15 repetitions; individual timings retained in timings.json. No GPU job runs.

RSS includes the common Python/PyTorch harness and Lana worker where applicable; sampled process-tree RSS can miss short spikes and double-count shared pages. OS self peak is exact process high-water but excludes the worker. Peak-above-baseline is not isolated model memory. memory.csv and each run retain training sampled peaks, per-condition sampled inference peaks, and OS self peaks. Oracle and perturbed conditions reuse the worker within each model job, so their RSS also reflects earlier requests and allocator caches. Latency is timed separately from memory polling. Training is instrumented, so training times include polling overhead. No architecture-wide memory ratio is inferred.

| Model | Fit wall s | Raw-text median ms | p95 ms | Sampled inference tree peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Lexical | 0.055 ± 0.003 | 0.038 ± 0.019 | 0.062 ± 0.020 | 452.428 ± 0.589 |
| Positional | 0.010 ± 0.001 | 0.027 ± 0.015 | 0.040 ± 0.014 | 452.125 ± 0.490 |
| Transformer | 12.129 ± 1.176 | 0.279 ± 0.100 | 0.359 ± 0.089 | 696.634 ± 1.106 |
| LPLM full | 1.053 ± 0.034 | 1.085 ± 0.049 | 1.259 ± 0.083 | 1069.175 ± 19.886 |
| LPLM ablated | 1.253 ± 0.033 | 1.141 ± 0.125 | 1.338 ± 0.138 | 1058.991 ± 4.930 |
| LPLM oracle | 1.053 ± 0.034 | 1.116 ± 0.059 | 1.277 ± 0.049 | 1229.416 ± 6.868 |
| LPLM perturbed | 1.053 ± 0.034 | 1.160 ± 0.083 | 1.363 ± 0.116 | 1203.787 ± 27.584 |
| Ablated oracle | 1.253 ± 0.033 | 1.226 ± 0.134 | 1.460 ± 0.242 | 1241.409 ± 18.437 |

## Interpretation

1. **Lexical baseline:** full LPLM is 58.33 percentage points ahead on compositional complete events. Unordered statistics cannot resolve matched role swaps; their identical inputs impose a 50% per-sentence upper bound and 0% both-members accuracy for a deterministic model.

2. **Positional baseline:** full LPLM minus positional is 0.00 points. This study does not establish an accuracy gain over the strongest simpler raw-text representation.

3. **Role corruption:** retrained ablation loses 50.38 points; inference-only corruption loses 50.38 points. Explicit role labels causally affect this implementation. Retraining preserves predicate counts because the count learner does not train participant copying.

4. **Composition:** full LPLM binds held-out familiar-entity combinations at 100.00%. This demonstrates generalization through explicit role binding. Learning the binding operation from scratch is not a requirement for that architectural result; the positional comparator tests whether graph representation adds an advantage on these examples.

5. **Depth:** full typed-query mean accuracy at depths 1/2/4/8 is 100.00%/100.00%/100.00%/100.00%. Full continuation exact accuracy is 36.41%/25.08%/16.56%/10.55%. Successful joins do not imply successful probabilistic prediction; the existing predictor only reads the final surface event.

6. **Cost:** full parsed inference averages 1.0854 ms versus positional 0.0270 ms and Transformer 0.2788 ms across seed medians. The measured accuracy gain over lexical may matter if a bag of words is the only alternative; it does not justify the extra cost over the positional comparator on this grammar. No broad deployment-cost conclusion follows.

7. **Responsible component:** fixed grammar parsing plus role-based participant copying accounts for role sensitivity and held-out binding. The learned frequency table selects continuation predicates. Separately, typed joins account for deterministic depth-query correctness. The existing probabilistic predictor does not consume those joins or receipt conclusions. Ablation demonstrates use of role labels, while the positional tie prevents attributing unique predictive information to graph storage or relational inference. This is evidence about explicit representation in a restricted synthetic domain, not overall language-model superiority.

Five seeds characterize variability for this task, not all language tasks. Deterministic labels remove the earlier experiment’s 0.75 sampling ceiling. There is no pretrained model, hyperparameter sweep, energy measurement, free-form language test, negative/ambiguous query prevalence estimate, or GPU optimization. Multi-hop distractors have distinct typed roles/themes and no competing valid GIVE chain; harder ambiguous worlds would need a different task contract. The Transformer receives raw-token supervision while LPLM includes hand-written grammar and copy knowledge.

## Inference traces

paired_examples.json retains swapped sentences, expected/predicted complete tuples, predicates, role bindings, supporting edge IDs, receipt rule matches, oracle graphs, and depth-query joins for every seed and condition. Trace annotations come from actual Lana execution.

**LPLM full seed 101:** `Harper slept. Harper slept. It rained. It rained. Elizabeth gave Samuel a bowl.`
Expected `Samuel read the bowl.`; predicted `Samuel read the bowl.`. Predicate/modifier `GIVE:plain`, agent `Samuel`, theme `bowl`, support `[[7], [8], []]`. Separate matched receipt rules: `[{"arguments": ["Samuel", "bowl"], "event": 5, "predicate": "RECEIVED", "rule": "give_receipt_v1", "status": "entailed", "support": [6, 7, 8]}]`.

**LPLM ablated seed 101:** `Harper slept. Harper slept. It rained. It rained. Elizabeth gave Samuel a bowl.`
Expected `Samuel read the bowl.`; predicted `Elizabeth read the bowl.`. Predicate/modifier `GIVE:plain`, agent `Elizabeth`, theme `bowl`, support `[[6], [8], []]`. Separate matched receipt rules: `[{"arguments": ["Elizabeth", "bowl"], "event": 5, "predicate": "RECEIVED", "rule": "give_receipt_v1", "status": "entailed", "support": [7, 6, 8]}]`.

## Figures

![accuracy by model](charts/accuracy_by_model.png)

![accuracy by depth](charts/accuracy_by_depth.png)

![graph ablation](charts/graph_ablation.png)

![latency accuracy](charts/latency_accuracy.png)

![accuracy across seeds](charts/accuracy_across_seeds.png)

## Reproduction

From the repository root: `bash experiments/lplm/run_relational_necessity.sh`. Uses the existing .venv and pinned requirements.txt; no packages are installed by the runner. Set LANA_BIN to select a compatible worker binary. The default runs the new tests, compiles only the experiment dispatch, regenerates five independent corpora, trains all 25 model/seed jobs, benchmarks, and recreates this report. Optional --epochs/--repeats change the recorded budget (minimum 1/5).

metrics.csv contains per-seed per-condition scores and both swap-member accuracies. ablation_results.csv isolates graph conditions. scaling_results.csv includes actual depth continuation and typed-query timings; N/A query rows for baselines are intentionally absent. runs/ contains checkpoint/training histories and raw measurements. environment.json hashes the executable and sources and records dirty-tree provenance; manifest.json hashes each full partition. Previous data/, results/ and Lana implementation remain separate. tests.txt retains the executed automated suite.
