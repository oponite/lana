# LANA-GHOST Paradigm Validation Suite

This suite tests whether selective computation over expandable learned memory
produces six measurable capabilities. It does not prove intelligence.

The suite is designed for Lana 2.1.0. It reuses the verified sparse-memory
runner where possible. Existing sparse-memory results are prior evidence only;
final results must be rerun with this contract.

## Run

```bash
experiments/ghost_paradigm/run_all.sh --tiny
experiments/ghost_paradigm/run_all.sh --final
```

The runner requires an existing `lana`/`lanavm` build. It never changes VM
limits and records a blocked result when a limit is reached.

## Gates

| Gate | Question |
| --- | --- |
| 1 | Is the operational architecture more than hierarchical MoE plus paging? |
| 2 | Are the predictions preregistered and falsifiable? |
| 3 | Do the six capabilities appear across three task families? |
| 4 | Does GHOST beat serious matched baselines in a useful regime? |
| 5 | Does useful accumulated knowledge reduce the cost of new capability? |

The previous six experiments are Gate 3 capability tests: capacity scaling,
distractor memory, transfer, composition, continual revision, and adaptive
computation. Gate 5 repeats the transfer and composition probes causally across
memory checkpoints.

## Discovery controls

The existing 11 regime-code features are retained as a `supplied-structure`
control. They are not evidence of learned route discovery.

The primary `learned-route` arm hides regime and unit identities from the
router. It trains from ordinary `(input, target)` examples, selects from the
unit registry, and is evaluated on randomized unit assignments and held-out
context values. Hidden route labels are used only by the evaluator.

The primary composer receives the unit registry, type signatures, candidate
outputs, and the requested output type. It learns compatibility from other
combinations and searches for a chain. The withheld chain is evaluator-only.
Oracle and random composition are controls, not primary evidence.

## Statistics

Every primary comparison uses three fixed seeds and five independent task
instances per seed. The seed is the statistical block. The suite reports a
paired 95% Student-t confidence interval across the three seed aggregates
(`t(0.975, 2) = 4.303`). A threshold passes only when the point estimate and CI
lower bound meet it and at least two seed blocks are in the required direction.
Non-degradation uses the CI upper bound. Censored learning targets are never
silently discarded.

## Resource accounting

Learned state is measured directly from tensor manifests:

- `C_total`: all learned parameter payload bytes and parameters.
- `C_resident`: unique learned payloads materialized in the process.
- `C_active(x)`: unique learned payloads executed for input `x`.
- `peak_RSS`: physical process memory, reported separately.

JSON metadata, code, inputs, allocator overhead, and VM memory are excluded
from learned-state byte totals. RSS is not used as a substitute for direct
materialized-state accounting.

The model-size stress test holds 128 units and five selected units fixed while
testing neural widths 4, 16, and 64 with no-cache, bounded-cache, and
all-resident modes.

## Gate 5 causal design

One fixed held-out probe manifest is created per task family before final runs.
The same probe pool, adaptation examples, checkpoints, and test sets are used
for 0, 10, 25, 50, and 100 accumulated skills and for dense, MoE, retrieval,
and fresh baselines. Each probe starts from a fresh serialized snapshot copy.

Related and unrelated memories are matched for unit count, parameter count,
and serialized bytes. The primary causal statistic is:

```text
relatedness_effect = related_memory_savings - unrelated_memory_savings
```

## Interpretation

Each run writes `config.json`, `metrics.json`, and `summary.md`. The summary
starts with a verdict, the observed result, and one plain-English sentence
explaining its meaning. The final report gives separate capability and gate
verdicts and answers the ten research questions without an average score.
