# Implemented decisions

This ledger preserves why established Lana behavior exists after retirement of
the proposal archive. It is historical and non-normative. The authority order
in `GOVERNANCE.md` controls; change the highest applicable specification before
changing an implementation.

Current implemented boundaries used by this ledger are fixed bootstrap count
`2000`, dedicated `FORCE` and `BOOTSTRAP` instructions, no shipped `std/ml`
module, named `train`, `infer`, `gpu`, `ffi`, and `net` capabilities, the REPL
commands documented in `docs/spec/SPEC.md`, and the Rust-only runtime.

| ID | Implemented decision | Current authority |
| --- | --- | --- |
| D001 | Add `probability(p)` as exact shorthand for a zero-disposition STATE. | `docs/spec/SPEC.md` |
| D002 | Provide read-only deterministic STATE_DIST inspection as JSON and DOT. | `docs/spec/SPEC.md` |
| D003 | Emit LABC v2 by default while retaining published-version loading. | `docs/spec/BYTECODE.md` |
| D004 | Add immutable tensors, broadcasting, views, reductions, and explicit CPU/Metal matrix backends. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D005 | Expose validated density operators, POVMs, channels, observables, and their linear-algebra operations. | `docs/spec/SPEC.md`, `docs/papers/semantics.md` |
| D006 | Make training return auditable parameters, step history, and replay state from explicit initial parameters. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D007 | Differentiate supported STATE-tensor operations without weakening STATE validity. | `docs/spec/SPEC.md`, `docs/papers/semantics.md` |
| D008 | Represent tensor prediction uncertainty explicitly and propagate it through supported operations. | `docs/spec/SPEC.md` |
| D009 | Add bounded MCMC, variational, and sequential Monte Carlo inference descriptors and results. | `docs/spec/SPEC.md` |
| D010 | Support explicit incremental training updates over recorded training state. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D011 | Use the derivation DAG for pure reverse-mode `grad` and `vjp`. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D012 | Gate training, inference, GPU transfer, FFI, networking, and execution with explicit capabilities. | `docs/spec/SPEC.md` |
| D013 | Check model-graph shapes through ordinary typed ADTs and exhaustive matching. | `docs/spec/SPEC.md` |
| D014 | Record complete run state for deterministic replay and explicit resume. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D015 | Add bounded lazy relational datasets with persistence and provenance. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D016 | Reserve `std/` for source-level standard modules over explicit host calls. | `docs/spec/SPEC.md` |
| D018 | Add capability-gated bounded native-library calls without creating a public Lana C ABI. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D019 | Add capability-gated sockets and HTTP with verified TLS and explicit nondeterminism. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D020 | Add a stateful error-recovering REPL over the normal compiler and VM. | `docs/spec/SPEC.md` |
| D021 | Add deterministic text, Unicode, formatting, and bounded regular-expression operations. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D022 | Add immutable sets, lazy generators, comprehensions, and iterators. | `docs/spec/SPEC.md`, `docs/spec/BYTECODE.md` |
| D023 | Add deterministic native JSON plus explicit CSV file operations. | `docs/spec/SPEC.md` |
| D024 | Add cold futures and a deterministic single-threaded async event loop. | `docs/spec/SPEC.md`, `docs/spec/BYTECODE.md`, `docs/spec/VM.md` |
| D025 | Expose the Rust compiler and VM through bounded WebAssembly `check` and `run` bindings. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D026 | Adopt the language design charter and review questions. | `docs/spec/SYNTAX.md` |
| D027 | Add explicit f32, f16, and bf16 tensor storage and precision rules. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D028 | Add explicit tensor-device transfer and resident Metal execution for supported tensor and training operations. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D029 | Bind execution plans to opaque origin capabilities, authorization, and durable receipts. | `docs/spec/SPEC.md` |
| D030 | Preserve distinct definite, possibility, distribution, joint, and path Information forms. | `docs/papers/semantics.md`, `docs/spec/SPEC.md` |
| D031 | Make the Rust implementation canonical and retire the public C distribution and ABI. | `docs/spec/VM.md` |
| D032 | Add application-driven durable future messages with atomic, idempotent transitions. | `docs/spec/SPEC.md` |
| D033 | Add process-local persistent live programs with named registrations and atomic observations. | `docs/papers/semantics.md`, `docs/spec/SPEC.md` |
| D034 | Reuse immutable autodiff provenance strings without changing observable behavior. | `docs/spec/VM.md` |
| D035 | Run the self-hosted compiler with a 512 MiB memory limit and 50,000,000 instructions so the bootstrap is not dominated by collection under memory pressure. | `docs/spec/SPEC.md`, `docs/spec/VM.md` |
| D036 | Make statement semicolons optional: a line break outside `( )` and `[ ]` ends a statement, and an optional continuation must stay on the statement's line. This is a recorded exception to SYNTAX-2. | `docs/spec/SPEC.md`, `docs/spec/SYNTAX.md` |

The package-manager proposal formerly numbered 17 was never implemented as
accepted behavior and is intentionally absent. Current hosted packages are
specified directly in `docs/spec/SPEC.md` and `docs/spec/VM.md`.
