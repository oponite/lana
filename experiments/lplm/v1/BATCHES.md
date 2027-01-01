# Implementation checkpoints

All edits are scoped to `experiments/lplm/v1/`. The pre-existing experiment,
tracked dirty work, and Git index were preserved. No new dependency was added.

| Batch | Boundary | Verified checkpoint |
| --- | --- | --- |
| 1 | Identity, arbitrary role bindings, canonical propositions, structural queries | 3 CLI-backed tests passed |
| 2 | Signed bounded rules, safe variable binding, assertion support | 6 tests passed; cycles, unsafe heads, and exhausted budgets rejected |
| 3 | Local disputes, explicit uncertainty, hypothetical contexts | 9 tests passed; negative facts and context isolation verified |
| 4 | Withdrawal, explicit resolution, independent support, local cache invalidation | 12 tests passed; deterministic recovery and unaffected cached queries verified |
| 5 | Controlled language, realization, learned successor distributions | 17 tests passed; unseen conditions remain unknown and predictions add no facts |
| 6 | Context/predicate indexes, bounded cache, independent CPU scheduling, runnable demo and contracts | Final suite: 25 tests passed |

Each checkpoint passed `git diff --check` before its dependent batch proceeded.
Final inspection additionally checked whitespace in every new file, because
ordinary Git diff does not include untracked files.

## Final qualification

Runtime built from the current dirty checkout using:

```sh
python3 tools/build.py build --output target/lplm-v1-runtime
LANA_BIN="$PWD/target/lplm-v1-runtime/bin/lana" python3 -m unittest discover -s experiments/lplm/v1/tests -v
git diff --check
```

Observed result on macOS 26.6 arm64: **25 tests passed**. Runtime reports
`Lana 4.1.0 (LABC v2, Rust VM, native compiler)`.
Runtime SHA-256:
`3385d9bbc49e04913fdc7df021d1a4faf86b6928ce09a85e1659497eaf35563c`.

The suite compiles the actual Lana modules and exercises Rust CLI processes
through the existing Python bridge. It also invokes the standalone demo CLI,
checks its failure exit status, verifies library mutation isolation, tests
40 named roles, tests the 32-entry cache bound, and compares semantic results
with one and two independent CPU workers. Transport timings are excluded from
equivalence comparisons. The indexed factual query succeeds with a three-unit
reasoning budget despite 35 unrelated predicate/assertion groups.

This is bounded local acceptance evidence, not a Lana release qualification,
performance speedup, predictive-quality result, or proof of the architecture.
The full Lana release gates, the prior Transformer experiment, large-scale
benchmarks, and optional GPU execution were not run. Operational restrictions
and the remaining optional GPU work are stated in `README.md`.
