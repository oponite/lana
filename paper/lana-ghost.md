# LANA-GHOST: Lazy, Hierarchical Addressing of Versioned Learned Knowledge

*First technical research-paper draft — ML systems and programming languages*

## Abstract

This paper introduces LANA-GHOST, an architecture for separating total learned
capacity from resident model state and active computation. LANA-GHOST organizes
learned knowledge into independently addressable, versioned units. A small
resident router selects a bank, a bank router selects a unit, and only the
selected unit is materialized and evaluated. The architecture treats learned
capacity as a virtualized resource: a large logical knowledge space is exposed
through a comparatively small dynamically materialized working set.

The central claim is:

> A learned system can decouple total learned capacity from resident model
> state and active computation by organizing knowledge into independently
> addressable, lazily materialized units selected through hierarchical routing.

This is a systems claim, not a claim about general intelligence. The paper
defines stored, resident, and active learned state; specifies a reproducible
architecture and measurement protocol; distinguishes semantic knowledge-unit
lifecycle from cache management; and reports the current sparse-memory
experiment in this repository. The current evidence supports capacity/active-
work decoupling through 512 specialist models on a synthetic task, but does
not establish lower end-to-end latency or lower process RSS than the tiny dense
baseline. Routing, materialization, runtime allocation, and the unchanged Lana
instruction limit remain practical constraints.

## 1. Introduction

Large learned systems often combine a large stored representation with a much
smaller computation path. Mixture-of-Experts (MoE) systems use sparse routing;
model-offloading systems move weights between storage and memory; retrieval
systems address external information. LANA-GHOST studies a related but more
general systems boundary: learned knowledge is represented as individually
addressable program state with explicit identity, revision, provenance,
materialization, and lifecycle.

The core systems question is:

> How much learned knowledge can a system possess if possessing that knowledge
> does not require keeping all of it resident or executing all of it for every
> inference?

The concrete question is whether total learned capacity can grow substantially
while prediction quality remains approximately stable, active work remains
bounded or slowly growing, resident learned state grows more slowly than total
learned state, and routing/materialization overhead remains acceptable.

LANA-GHOST does not claim AGI, consciousness, human-like intelligence, a
universal theory of intelligence, or superiority to all dense or MoE systems.
It does not claim novelty for sparse activation, hierarchical routing,
conditional computation, caching, offloading, or external memory as isolated
mechanisms. Its proposed distinction is the combination of independently
versioned and typed Knowledge Units with an explicit learned-memory lifecycle
and a programming-language runtime boundary. That distinction requires a
complete related-work comparison and is not assumed here.

## 2. Research Questions and Hypotheses

RQ1. Can total learned capacity increase while active learned state remains
approximately constant or grows much more slowly?

RQ2. Can total learned capacity increase without proportional growth in
resident learned state?

RQ3. Can specialist Knowledge Units preserve or improve task quality?

RQ4. Can learned routing select relevant Knowledge Units accurately?

RQ5. Can routing remain cheap enough not to erase sparse-computation savings?

RQ6. How much latency does lazy materialization introduce?

RQ7. How much does bounded caching reduce materialization cost?

RQ8. What happens under low-locality workloads with poor cache hit rates?

RQ9. At what scale does the bottleneck shift among routing, storage, memory
bandwidth, VM execution, and unit computation?

RQ10. Can LANA-GHOST outperform a quality-matched dense baseline in a useful
operating regime?

The primary falsifiable hypothesis is:

> For fixed top-k selection and fixed router depth, increasing the number of
> stored Knowledge Units increases total learned capacity faster than active
> learned state, while quality remains within a predeclared tolerance and
> residency does not grow proportionally.

The hypothesis is rejected for a workload if quality falls outside the
predeclared tolerance, resident learned state grows proportionally with stored
state, or routing and materialization make the operating point impractical.

## 3. Definitions and System Model

### 3.1 Knowledge Unit

A Knowledge Unit is a versioned, typed representation of information about a
modeled value, variable, relationship, or event, together with the conditions
under which that representation is valid and evaluable.

It is the smallest independently addressable learned object in LANA-GHOST. It
is not restricted to a neural-network expert. It may represent neural-network
parameters, regression models, probabilistic models, statistical
relationships, state estimates, rules, learned functions, symbolic
relationships, or other evaluable learned representations.

The conceptual record is:

```text
K = (
    identity,
    type,
    revision,
    representation,
    subject,
    validity_conditions,
    evaluation_conditions,
    provenance,
    dependencies,
    uncertainty,
    resource_metadata
)
```

This is a semantic design, not a claim that every field exists in the current
experiment. `identity` distinguishes a logical unit. `revision` identifies an
immutable version. `representation` is the executable or evaluable content.
`subject` identifies what is modeled. Validity and evaluation conditions state
when the unit applies and what is required to run it. Provenance records how it
was derived. Dependencies identify required inputs or units. Uncertainty is
explicit where applicable. Resource metadata may record serialized size,
materialization cost, expected execution cost, or usage statistics.

LANA’s semantic model distinguishes information from the concrete value it may
describe. Its information alternatives include definite values, possibilities,
distributions, joints, and guarded paths. Provenance is an immutable derivation
DAG and is not part of mathematical equality. These semantics motivate the
Knowledge Unit abstraction; they do not imply that the current experiment
implements the full record above.

### 3.2 Learned capacity

`C_total` is the total stored learned representation available to the system.
Report at least:

```text
C_total_params = learned scalar parameters across units and routers
C_total_bytes  = serialized bytes of all learned representations
```

Parameter count is useful for the homogeneous synthetic experiment. Bytes are
the more general measure for heterogeneous Knowledge Units. Neither measure is
Shannon information, semantic information, intelligence, or theoretical VC
capacity.

### 3.3 Resident and active state

`C_resident(t)` is learned representation materialized in the process working
memory at time `t`. It includes resident routers, resident units, cached units,
and learned lookup/index structures. It excludes Lana VM baseline memory,
program code, unrelated dataset buffers, and allocator overhead where those can
be separated. Peak learned residency is:

```text
C_resident_peak = max_t C_resident(t)
```

If only process RSS is measurable, report baseline RSS separately:

```text
incremental_RSS = peak_RSS - baseline_Lana_process_RSS
```

RSS is a proxy. Allocator retention and runtime data can make it substantially
larger than learned bytes.

For input `x`, `C_active(x)` is the learned representation whose executable
operations actually participate in producing the prediction. Stored but
unexecuted units are not active. Active parameters and computation are not
identical: active parameters may be constant while VM instructions, FLOPs,
dispatch, routing, or I/O grow.

The central distinction is:

```text
stored knowledge   >= resident knowledge >= active knowledge
```

The desired regime is:

```text
C_total >> C_resident >= C_active
```

### 3.4 Materialization, laziness, and cache

Materialization transforms a stored representation into the in-memory
executable form required for evaluation. It may include storage reads,
deserialization, allocation, tensor construction, model reconstruction, and
device transfer.

A unit is lazy only when its executable representation is not materialized until
routing or another explicit operation demands it. An inactive resident unit is
not lazy.

The cache is a bounded collection of materialized units or bank routers retained
to avoid future materialization. Every experiment must specify cache capacity,
replacement policy, contents, and whether capacity is measured in units or
bytes. The cache hit rate is:

```text
cache_hit_rate = cache_hits / routing_requests
```

Cold inference requires materialization of a selected unit. Warm inference can
reuse a selected resident or cached unit. Cold and warm measurements are not
interchangeable.

### 3.5 Routing, banks, and experts

Routing is learned memory addressing:

```text
R0(x) -> b
Rb(x) -> k
y = K_k(x)
```

`R0` selects a bank `b`; the bank router selects Knowledge Unit address `k`;
the unit computes `y`. Router accuracy is reported only where ground-truth
route labels exist. A perfect router is an upper-bound control, not a deployment
assumption.

A bank is an addressable collection of units sharing a routing domain and
residency boundary. An expert is the name for the specialist models in the
current experiment. An expert is one possible subtype of Knowledge Unit.

### 3.6 Quality, latency, and throughput

Quality is task-specific and must be defined before evaluation. This draft uses
classification accuracy and Brier loss. A quality-equivalent comparison uses a
predeclared tolerance `epsilon`:

```text
abs(Q_ghost - Q_dense) <= epsilon
```

Otherwise, report the quality/resource tradeoff rather than calling the systems
equivalent.

End-to-end latency is wall-clock time from receiving prepared input to the
prediction. Where measurable:

```text
T_total = T_routing + T_materialization + T_expert + T_other
router_fraction = T_routing / T_total
```

Throughput is predictions per second, with batch size, hardware, process state,
and cold/warm state reported.

## 4. Knowledge Lifecycle

LANA-style value semantics make semantic updates append-only:

```text
construct -> derive -> publish revision -> route -> materialize -> evaluate
          -> observe outcome -> derive revised unit
          -> retain, cache, merge, archive, or delete by policy
```

Construction creates a root or learned representation. Assignment only binds a
value to a name and does not create semantic knowledge. Derivation creates a new
node after the result validates. Observation is an information event that may
refine a value and publish a new revision atomically.

An update does not modify a unit in place. It creates a new revision or new
derived unit; the prior revision remains identifiable under retention policy.
Revision identity should be represented as a logical unit ID plus a revision ID.

Merge applies an explicit operation to compatible units. It must define accepted
types, compatibility, result type, provenance, uncertainty, and conflict
behavior. Merge is not generic concatenation. A dependency edge does not imply
causality.

Eviction removes a materialized unit from the resident working set but does not
remove its stored representation. Archive removes a unit from normal active
selection while retaining recoverable content and history. Delete removes
persisted representation only when retention and provenance requirements permit.
These operations must remain distinct:

```text
eviction != archive != deletion
```

The current experiment implements file-level lazy retrieval and bounded expert
caching. It does not implement a general Knowledge Unit archive, deletion
policy, learned placement policy, or full revisioned knowledge store.

## 5. LANA-GHOST Architecture

```text
                    INPUT
                      |
                      v
             fused tiny root router
                  always resident
                      |
                 choose bank
                      |
                      v
                bank router
                lazy / cached
                      |
                choose unit
                      |
                      v
              Knowledge Unit
                lazy / cached
                      |
                      v
                   evaluate
```

The residency hierarchy is:

```text
HOT   global router and minimal indexing machinery
WARM  cached bank routers and recently selected units
COLD  complete persisted Knowledge Unit store
```

The global router reduces the address space to a bank. The bank router resolves
the bank to a unit. Top-1 inference materializes one selected unit. Top-k is a
future extension and is not assumed here.

The current experiment uses a fused hierarchy. A bank’s binary routing scores
can be represented as one matrix operation:

```text
z = W x + b
```

Fusion reduces dispatch, tensor construction, allocation, and interpreter/VM
overhead. Fusion and hierarchy address different problems: fusion reduces the
cost of invoking routers; hierarchy reduces the routing address space and
resident state.

## 6. Implementation in Lana 2.1.0

The experiment is in `experiments/sparse_memory`. It does not modify Lana’s
compiler, VM, or semantics. It generates 100,000 deterministic 16-feature
binary-classification examples from hidden regimes. Eleven features encode the
regime as ordinary signed bits; five features carry regime-specific threshold
signals. Training and validation contain 16 rows per regime. Evaluation uses an
exact balanced 8,192-row sample.

The dense baseline is one 16-input `logistic_binary` model. Sparse inference
uses a resident root router, a bank router loaded or cached on demand, and one
5-input `logistic_binary` expert loaded from an independent JSON artifact on a
cache miss. The expert LRU cache has size 0, 1, or 4. Timing includes routing
and expert deserialization. RSS is measured rather than inferred because
eviction does not guarantee immediate allocator-page return.

The runner preserves Lana’s documented 256 MiB memory and 50,000,000-instruction
limits. Dense training at larger scales is therefore a real experimental
constraint, not silently removed.

## 7. Experimental Method

The primary reported run is `experiments/sparse_memory/results/run.tYBhK0`.
It contains exact result JSON, manifests, summaries, and a blocked marker for
the 2,048-expert attempt. The run evaluates learned Sparse-4 against Dense for
8, 32, 128, and 512 experts. The 8-expert stage additionally evaluates Random-4,
Perfect-4, and All-expert controls.

The experiment reports accuracy, Brier loss, router accuracy, total and active
parameters, serialized bytes, peak and warm RSS, baseline and incremental RSS,
cold and warm latency, throughput, router and expert-load latency, and cache
hit/miss rates.

The repository’s acceptance label is `SUPPORTED` when capacity is at least 10x,
accuracy is within one percentage point of the matching dense result, peak RSS
is below 2x, and warm speed is at least half of dense speed. This is an
experiment-specific decision rule, not a general theorem.

## 8. Results

The values below are copied from the newest complete scaling summary,
`run.tYBhK0/summary.json`. Latencies are nanoseconds; RSS is MiB. Sparse values
use the learned Sparse-4, cache-size-4 configuration.

| experts | dense accuracy | sparse accuracy | dense params | sparse total params | sparse active params | sparse stored bytes | dense peak RSS | sparse peak RSS | dense warm ns | sparse warm ns | capacity ratio | speed ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.84131 | 0.89380 | 17 | 99 | 57 | 5,093 | 9.000 | 10.985 | 35,447 | 48,469 | 5.82 | 0.731 |
| 32 | 0.89551 | 0.88818 | 17 | 430 | 91 | 21,229 | 9.078 | 12.391 | 37,509 | 56,448 | 25.29 | 0.664 |
| 128 | 0.93738 | 0.89368 | 17 | 1,652 | 125 | 71,306 | 9.032 | 13.125 | 38,604 | 57,156 | 97.18 | 0.675 |
| 512 | 0.87634 | 0.89319 | 17 | 6,438 | 159 | 284,001 | 9.032 | 14.750 | 35,728 | 53,771 | 378.71 | 0.664 |

Across 8→512 experts, sparse total parameters and stored bytes increase
substantially. Sparse active parameters increase from 57 to 159 because the
hierarchy adds routing work as the bank address space grows; the data therefore
does not support a claim of constant active learned state. The growth is much
slower than total parameters in this run.

Sparse quality is stable near 0.89 across the scaling curve, but it is not
quality-equivalent to every dense row under a one-percentage-point tolerance:
the dense baseline varies with the independently trained scale-specific split.
This is a synthetic capacity-scaling result, not a universal quality claim.

The 8-expert controls report learned and perfect routing accuracy of 1.0 and
identical accuracy of 0.89380. Random routing reaches 0.81580 accuracy, while
all-expert evaluation reaches 0.86304 and takes 131,592 ns warm versus 48,469 ns
for Sparse-4. These controls support the importance of correct specialization
and the cost of evaluating every expert on this workload.

At 512 experts, Sparse-4 has a 97.18% capacity ratio relative to the dense
parameter count, a 2.47% active-to-total parameter ratio, 1.63x peak RSS, and
0.664 warm speed ratio. Its measured routing fraction is 0.291. The 512 run
completes; the 2,048 attempt is blocked during dense training by the unchanged
50,000,000-instruction limit.

The cache-size-4 workload has a 0.9792 hit rate. Cache size 0, 1, and 4 at 512
experts produce warm latencies of 88,426 ns, 66,134 ns, and 53,771 ns,
respectively. This demonstrates a cache effect for the evaluated access order,
not a workload-independent guarantee.

The repository’s summary labels the run `SUPPORTED` under its local acceptance
rule. The scientifically narrower conclusion is: the run supports decoupling
of stored capacity from active learned parameters and shows sub-proportional
measured RSS growth through 512 experts, but it does not show sparse latency or
RSS superiority over the tiny dense baseline.

## 9. Ablations and Required Follow-up Measurements

The implemented 8-expert controls isolate routing and sparse execution:

| ablation | isolates |
|---|---|
| Random routing | cost of incorrect learned addressing |
| Perfect routing | upper bound on routing error, not a deployment condition |
| All-expert execution | cost of removing sparse selection |
| Cache 0/1/4 | materialization and locality effects |

The experiment should be extended, where implementation permits, with all-
resident versus lazy units, flat versus hierarchical routing, and separate
versus fused router operations. Each comparison must report cold and warm
states, hardware, batch size, and process baseline.

At least two access sequences are required for cache conclusions: a
locality-rich sequence and a low-locality approximately uniform sequence. A
high hit rate on the first cannot be generalized to the second.

## 10. Scaling Analysis

The architectural target is:

```text
C_total(N) increases with N
C_active(N) grows slowly for fixed top-k and router depth
C_resident(N) grows substantially slower than C_total(N) under bounded caches
```

These are targets, not formal asymptotic guarantees. A formal `O(1)` claim is
not justified unless router size, index size, cache bounds, materialization
buffers, and implementation behavior are all included in the proof.

The current run demonstrates an empirical curve through 512 experts. It does
not establish behavior at larger scales because the 2,048 attempt is blocked,
the routers are small synthetic models, and measured RSS is dominated partly
by runtime and materialization overhead rather than expert weight bytes.

## 11. Related Work and Positioning

Sparse conditional computation and MoE architectures already establish learned
routing to a subset of parameters. Shazeer et al. introduced sparsely gated
MoE layers, and Switch Transformers studied simpler sparse routing at very
large model scale. LANA-GHOST should therefore not claim invention of sparse
activation, learned routing, or conditional computation.

Hierarchical MoE and modular networks also organize specialists and route among
them. LANA-GHOST’s proposed additional boundary is that the specialist is a
general typed Knowledge Unit with explicit identity, revision, provenance,
materialization, and lifecycle—not necessarily a neural expert. This is a
systems/programming-language distinction to evaluate, not an established
novelty claim.

Parameter offloading and weight paging separate storage from device residency.
They can already include placement, sharding, caching, and heterogeneous
residency. LANA-GHOST differs in making learned-unit addressing and lifecycle
explicit at the program/value level; it does not claim that existing offloading
systems lack these mechanisms.

Retrieval-augmented generation and external-memory systems address stored
information without placing all information in model parameters. LANA-GHOST
addresses executable learned representations and can include symbolic, rule,
statistical, or neural units. A fair comparison must hold task, quality, cache
state, storage medium, and end-to-end latency constant.

Representative references:

1. Shazeer et al., “Outrageously Large Neural Networks: The Sparsely-Gated
   Mixture-of-Experts Layer,” [arXiv:1701.06538](https://arxiv.org/abs/1701.06538).
2. Fedus, Zoph, and Shazeer, “Switch Transformers: Scaling to Trillion
   Parameter Models with Simple and Efficient Sparsity,”
   [arXiv:2101.03961](https://arxiv.org/abs/2101.03961).
3. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP
   Tasks,” [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
4. Rajbhandari et al., “ZeRO-Inference: Democratizing Massive Model
   Inference,” [DeepSpeed project description](https://www.deepspeed.ai/2022/09/09/zero-inference.html).

The related-work contribution of a final paper must be a claim-by-claim matrix
covering dense models, conditional computation, sparse activation, MoE,
hierarchical MoE, modular networks, offloading, retrieval augmentation,
memory-augmented networks, external memory, and neural-weight paging.

The following initial matrix states the comparison boundary without claiming
that any category has a single implementation:

| category | usually separates total capacity from per-input work? | relevant overlap | question for LANA-GHOST |
|---|---|---|---|
| Dense neural network | generally no | one resident parameterization is evaluated broadly | Can independent units reduce the resident working set without unacceptable overhead? |
| Conditional computation | yes, by skipping selected computation | input-dependent execution | Is the skipped state also independently stored and materialized? |
| Sparse activation | yes, for selected parameters or modules | sparse per-input activation | Does explicit unit lifecycle add useful control beyond sparsity? |
| Mixture-of-Experts | yes, through learned expert routing | learned routing and specialist computation | Can experts be general typed units rather than only neural experts? |
| Hierarchical MoE | potentially, through multi-level routing | bank-then-expert addressing | How do router depth and error propagation scale? |
| Modular neural networks | potentially | separately trained or reusable modules | Can module identity, revision, and provenance be first-class? |
| Parameter/model offloading | yes, between storage and memory/device | paging, placement, and transfer | Does language-level unit addressing improve auditability or lifecycle control? |
| Retrieval-augmented models | yes, for external information | addressable retrieval memory | How does executable learned state compare with retrieved context? |
| Memory-augmented networks | potentially | learned access to external memory | Is the memory item a typed, versioned evaluable unit? |
| External-memory systems | yes | storage/residency separation | What are the quality and latency costs of learned routing and materialization? |
| Neural-weight paging | yes | demand loading and caching of weights | Can the same boundary support heterogeneous non-neural Knowledge Units? |

This table is a research scaffold, not a novelty claim. Each row requires a
final paper to compare exact systems under matched quality, storage medium,
cache state, hardware, batch size, and end-to-end measurement protocol.

## 12. Discussion

The strongest supported statement is narrow: a system can store many
independently selected learned modules while evaluating only a small selected
subset, and a bounded cache can improve warm latency for a locality-rich
workload. The current implementation also shows that routing overhead can be a
larger practical concern than expert computation. At 512 experts the sparse
system has much greater stored parameter capacity and only 159 active
parameters, but it remains slower than the 17-parameter dense baseline.

The virtual-memory analogy is useful but limited. Conventional virtual memory
maps addresses mechanically; LANA-GHOST uses learned, fallible, semantic
routing. Misrouting can produce a valid-looking but irrelevant answer. The
architecture must therefore expose routing confidence, fallback policy, stale
unit policy, and audit provenance in future implementations.

## 13. Limitations

The current evidence is limited by synthetic workloads, small units, a tiny
dense baseline, CPU/VM execution, routing overhead, runtime/materialization RSS,
cache locality dependence, and the unchanged Lana instruction ceiling. It does
not evaluate large accelerators, large language models, multi-device placement,
heterogeneous units at scale, or production storage I/O.

Further risks include routing-index growth, hierarchical error propagation,
fragmented or redundant knowledge, inconsistent independently updated units,
catastrophic misrouting, stale units, provenance cost, version-history cost,
and the difficulty of comparing heterogeneous units by parameter count.

No result here supports a claim about AGI, consciousness, human-like
intelligence, or broad intelligence improvement.

## 14. Proposed Future Mechanisms

The following are proposed, not implemented by the current experiment:

```text
experience
    -> construct or derive Knowledge Unit
    -> type, version, and provenance
    -> place in memory hierarchy
    -> route
    -> materialize
    -> evaluate
    -> observe outcome
    -> derive revised unit
    -> retain, cache, merge, archive, or delete
```

Future work may learn placement, unit-creation thresholds, revision policy,
merge policy, bank reorganization, residency policy, archival policy, and
deletion policy. Such policies must be measured for quality, latency, memory,
storage, provenance, and recovery behavior separately.

## 15. Reproducibility Checklist

An implementation study should publish:

1. source revision and Lana version;
2. hardware, operating system, compiler, and runtime configuration;
3. dataset generator, seeds, split, and exact evaluation rows;
4. every unit and router artifact or a deterministic regeneration procedure;
5. cache size, replacement policy, access sequence, and cold/warm protocol;
6. parameter, serialized-byte, baseline-RSS, incremental-RSS, and peak-RSS
   measurements;
7. routing, materialization, expert, total latency, and throughput;
8. quality metrics and the predeclared quality tolerance;
9. successful, blocked, failed, and unsupported scales;
10. scripts that regenerate tables from raw result files.

## 16. Conclusion

LANA-GHOST frames learned capacity as a virtualized resource. Its central
separation is:

```text
stored knowledge != resident knowledge != active knowledge
```

The current Lana experiment provides evidence for this separation through 512
independently stored specialist models on a deterministic synthetic task. It
does not demonstrate end-to-end superiority over a dense baseline: sparse
inference is slower and has higher measured peak RSS, while routing and runtime
overhead dominate the small expert weights. The central claim therefore remains
supported as a bounded architectural observation, not established as a broad
efficiency theorem. Larger, quality-matched, locality-controlled, accelerator-
aware experiments are required to determine where the architecture is useful.
