# Changelog

## 4.5.1

Security fix and correctness fix.

- Security: `execution.authorize` now checks what was approved (D071). The
  decision's effect must be `"webhook"` and its target must equal the plan's
  path. Before, an approval for one action could authorize any webhook path.
- Values from one uncertain source stay linked through branches (D072).
  Branching on `x` and then combining the result with `x`, or with another
  branch on `x`, no longer creates impossible outcomes or a wrong definite
  `resolve` result. A nested guard already decided by an outer one runs only
  its possible side.
- Uncertain values made in different `fork` tasks are no longer mistaken for
  the same value (D073). Subtracting two of them could `resolve` to a wrong
  definite `0`; combining them is now refused, as for any unrelated values.
- Subsets of one source that cover different outcomes no longer line up by
  position; combining them is refused.

Breaking: `authorize` rejects decisions with another effect or target. A
branch result combined with an unrelated distribution now fails with
`LANA_ERR_UNSUPPORTED_OPERATION`, as the specification already required.

## 4.5.0

Training records what it did and meets Lana's uncertainty maths.

- A training result keeps a recipe, not copies (D067): its initial
  parameters, functions, optimizer, and data segments, plus the final state.
  Each step map is exactly `{epoch, batch, loss}`, where `loss` is the mean loss
  over the step's examples. `train` takes an optional eighth argument,
  `checkpoint_every`, and `resume(run, i)` replays from the latest checkpoint.
- `resume` after `update` now replays the update's own data. It used to replay
  the original data and batch size.
- Trained `params` have evidence status `modeled`, from one approximate
  derivation per `train`, `update`, or `resume` call.
- `train`, `update`, and `resume` share one step rule: a non-finite loss,
  gradient, or optimizer state fails. A complex or STATE `initial_params`
  fails with `LANA_ERR_UNSUPPORTED_OPERATION`; it used to crash.
- `infer` accepts a training result as `prior` (D068). Variational `infer` no
  longer panics when the model returns its parameter tensor.
- `std/core` adds `combine` (elementwise relationship-aware APPEND that can be
  differentiated and trained), `empirical_pair` and `empirical_triple` (binned
  tensors as finite joints for `entropy`, `mutual_information`, and `broja`),
  and `posterior_uncertainty`.
- An imported pure function stays pure, so it may be used inside `grad`,
  `vjp`, and `train`. Imported impure functions are still rejected.
- `std/decision.training_value_of_information` gives advisory continue/stop
  advice from paired held-out losses (D069).
- `distribution` and `kernel` are built in and need no import (D070).
- The compiler reports deprecations as warnings on standard error.

Deprecated, with errors from 4.7 (D070): `core.distribution` and `core.kernel`,
and naming a variable, function, or type after an information word such as
`sample`, `state`, or `evidence`.

Breaking: step maps no longer carry `parameters`, `gradient`, or
`optimizer_state`; `derivation(run.params).status` is `"modeled"`, not
`"exact"`.

## 4.4.1

Bug fix.

- `evidence` and `assume` labels that contain spaces, or look like a constant
  reference such as `"S1"`, now compile and keep their exact text. They
  previously failed with `LANA_ERR_FORMAT`, or for `"S1"` could take
  another string constant as the label. The
  compiler writes labels hex-encoded (`hex:...`) in textual assembly; bytecode
  is unchanged.

## 4.4.0

Worker programs over standard input.

- `read_line()` (D066, host ID 235) returns the next line of standard input
  without its line ending, `""` for an empty line, and `null` at end of input.
  A Lana program can now stay running as a worker: read a request line, `print`
  reply lines, repeat. Invalid UTF-8 fails with `LANA_ERR_FORMAT`; line bytes
  count against the memory limit, and waiting costs no instructions.
- Only the program that `lana run` or `lana run-bytecode` starts owns standard
  input. The bridge worker, live instances, `lana debug`, `lana test`, the
  WebAssembly bindings, and forked tasks refuse `read_line` with
  `LANA_ERR_UNSUPPORTED_OPERATION`.

No breaking changes. Bytecode that calls `read_line` needs Lana 4.4.0 or later.

## 4.3.0

GPU backend, GPU training, and stricter compilation.

Breaking changes. Each one is a security fix or a correction of unspecified
behavior; `docs/maintainers/VERSIONING.md` defines both kinds.

- `gpu_matmul` is retired (D041): it reached the GPU without a `gpu`
  capability. Compile-time uses are refused, and host ID 97 always fails with
  `LANA_ERR_CAPABILITY`. Use `to_device` then `matmul`.
- A call to an undefined function, or to a name an imported module does not
  export, is a compile error. Such calls previously compiled and failed only
  when they ran.
- `sgd(learning_rate)` defaults to momentum `0`, from an unspecified `0.9`.
- Non-finite numeric parameters, lazy bounds that are not whole numbers, and
  probabilities outside [0, 1] raise `LANA_ERR_INVALID_PARAMETERS` instead of
  propagating.
- Thirteen host calls no compiler ever emitted are retired (D065): the native
  library calls `ffi_load`, `ffi_declare`, and `ffi_call`; `adapter_load` and
  `adapter_fetch`; `store_get_at`, `store_snapshot`, and `store_commit_if`;
  and `tensor_alloc`, `tensor_add`, `tensor_sub`, `tensor_mul`, and
  `tensor_div`. Their IDs stay reserved, so old bytecode loads, but each call
  fails with `LANA_ERR_UNSUPPORTED_OPERATION`. Removing native-library loading
  is security hardening, not a fix for a reported vulnerability.
- `lana repl`, which no 3.x or 4.x CLI built, is removed from the
  specification, and the Rust-only signed relationship-claim API is removed
  from `lana-runtime` with its `ed25519-compact` dependency.

GPU backend. Tested on Apple Silicon (Metal) and on an NVIDIA GTX 1070 (CUDA),
including a 30B-parameter mixture-of-experts model streamed through an 8 GB GPU.

- Run on NVIDIA GPUs through CUDA (D058), behind the same device rules as
  Metal. `"gpu"` names the platform's GPU; `"metal"` and `"cuda"` name a
  backend, and `device(t)` reports it. A build without CUDA reports the GPU
  unavailable instead of falling back.
- Device tensors stay resident (D045): tensor operations, element-wise
  arithmetic, reductions, `softmax`, casts, and views run on the GPU without a
  CPU copy, and device views stay on the device (D053). Metal f32 results may
  differ from the CPU by f32 rounding and flush subnormals (D037, D038).
- Device work queues and is submitted together (D046), so a decode step waits
  on the GPU once. Every device operation re-checks its `gpu` capability
  (D040), so revocation stops GPU work at the next operation.
- New built-ins for transformer models: `concat`, `rope`, `attention` with
  block KV caches (D042, D049, D054), `topk` (D043), `rms_norm` and
  `silu_mul` (D046), `gptq_matmul` for GPTQ 4-bit weights with a storage-only
  `u32` dtype (D039, D043), and `affine_matmul` for MLX-layout 4-bit weights
  (D052). On Metal, `attention` uses the matrix units (D051) and
  `matmul(x, transpose(w))` with f32 weights has its own kernel (D056).
- Load weights without JSON: `read_tensor` reads raw tensor bytes (D044) and
  `safetensors_index` validates a SafeTensors header, including BF16 entries
  (D050, D057).
- `tensor_cache` and `cache_get` stream tensors larger than device memory
  through a cache with a hard byte budget (D047, D048), read by a persistent
  pool of 8 threads (D055).
- `--stats` reports device dispatches, uploads, reads, waits, and cache totals
  (D044).
- Tensor allocations refused at the memory limit collect, complete queued
  device work, and retry once before failing.

Autodiff and training.

- Differentiate tensor arithmetic with a number on either side, arithmetic and
  negation on differentiated numbers, and tensor indexing and slicing. These
  previously returned a silent zero gradient.
- Fail with `LANA_ERR_UNSUPPORTED_OPERATION`, naming the operation, when a
  differentiated output depends on its input through an operation without a
  reverse-mode rule, instead of returning a zero gradient.
- Visit each derivation node once per backward pass. Gradient cost was
  exponential in the number of reused values along a path. Gradients of graphs
  with reused values change in the last digits (summation order).
- Compute `number - tensor` and `number / tensor` in the stated operand order.
  They previously computed `tensor - number` and `tensor / number`.
- Pack `matmul` operands whose row stride is shorter than a row, such as
  transposed vectors. These previously aborted the process inside BLAS.
- Accept STATE tensors in `measure_with` through the differentiable
  measurement path.
- `sample` on a value whose type is known only at run time, such as a function
  parameter, now accepts any information value. Sampling a distribution or
  joint this way previously failed with `LANA_ERR_TYPE`; an unweighted
  possibility now fails with `LANA_ERR_UNSUPPORTED_OPERATION` instead of
  `LANA_ERR_TYPE`. State-distribution draws are unchanged for the same seed.
  Programs that sample this way now compile to LABC v5 instead of v2.
- `grad` and `vjp` accept `f32` CPU tensors and return `f32` gradients (D060).
  These previously failed with `LANA_ERR_TYPE` or returned `f64`. `cast` is now
  differentiable. `f16` and `bf16` inputs fail with
  `LANA_ERR_UNSUPPORTED_OPERATION`.
- `train`, `update`, and `resume` accept `f32` parameters and keep them `f32`.
  These previously wrote `f64` parameters after the first step and then failed
  with `LANA_ERR_TYPE`.
- `sgd(learning_rate)` defaults to momentum `0` (plain gradient descent), as in
  PyTorch. The unspecified default was `0.9`. Programs that relied on it must
  pass `sgd(learning_rate, 0.9)`; their training results change otherwise.
- Differentiate through `topk` values (D061). Gradients through `topk`
  previously were a silent zero. An operation that returns tensors in an array
  without a reverse rule now fails with `LANA_ERR_UNSUPPORTED_OPERATION`.
- `grad`, `vjp`, `train`, `update`, and `resume` work on GPU tensors (D062).
  Gradients and trained parameters stay on the GPU and match the CPU within
  `1e-4`. Several reverse rules previously failed with
  `LANA_ERR_INVALID_PARAMETERS`, and `train` failed with `LANA_ERR_CAPABILITY`.
- GPU training keeps gradients, optimizer state, and step history on the GPU
  (D063). Ten `sgd` steps on a 1024x1024 layer take 0.076 s, from 0.76 s.
  Gather, indexing, and `topk` gradients still compute on the CPU.

Language, runtime, and tools.

- A call to an undefined function is a compile error (`unknown function foo`).
  It previously compiled and failed with `LANA_ERR_FORMAT` only when the call
  ran, so a call on a path that never ran went unnoticed; such programs no longer
  compile. A qualified call through an import alias (`mod.name`) must name one
  of that module's exports.
- Calling a field name as a function, such as `params(r)` or `p(s)`, is a
  compile error that names the field form (`r.params`). It previously compiled
  and failed at run time with `LANA_ERR_FORMAT`. A program's own function with
  one of these names is unaffected.
- `dataset_values(snapshot)` reconstructs immutable native rows from a
  validated dataset snapshot.
- The Python, Neovim, and VS Code integrations accept Lana 3.0 or later, and
  the Python integration uses the persistent worker with any Lana 4.0 or later.
  They previously refused versions past 4.x.
- `json_parse` and map copies run in linear time, and maps of 32 entries or
  more keep a hash index. Parsing a 14.6 MB JSON file with 56,119 entries took
  11 s before.
- `lana new` names the project after its directory and rejects names
  `lana.toml` cannot hold.
- Documentation is reorganized into `docs/authority`, `guides`, `maintainers`,
  `reference`, and `history`. The LIP proposal system is retired in favor of
  the decisions ledger, `docs/maintainers/DECISIONS.md`.
- `docs/maintainers/VERSIONING.md` redefines the version axes: MAJOR for a
  change to `docs/authority/semantics.md` or to LABC loading, and a two-release
  deprecation window for removals.

## 4.2.0

- Accept decimal exponent literals such as `1e-5` and `2.5E+3`; an incomplete
  exponent is a lexical error.
- Keep unweighted guard paths unweighted: `sample` on them returns
  `LANA_ERR_UNSUPPORTED_OPERATION`. Weighted guards retain branch weights
  through pure operations.
- Use the checked tensor path for unaligned state views.
- Add the `lana_execution` VM fuzz target and expand CI and release checks.

Robustness and hardening. Security: store journals now reject symlinks,
non-regular files, and shared hard links (defense in depth; see `SECURITY.md`
for the trust model).

- Size legacy VM function frames safely when control flow crosses function
  boundaries or arguments occupy registers unused by the function body,
  including `ASYNC` argument ranges in the caller's frame.
- Document the trust model and private vulnerability reporting in `SECURITY.md`.
- Bound bootstrap temporary memory, sample counts, and native work; return
  structured errors instead of aborting the worker on oversized requests.
- Bound bytecode file reads before loading and preserve loader limit errors
  across CLI, worker, and live entry points.
- Publish store manifests and snapshots through exclusive temporary files;
  reject unsafe journal inputs and report uncertain commit outcomes with
  reopen guidance through CLI and Python errors.
- Update Rustls to 0.23.46, fixing five GitHub advisories against 0.23.44
  (two moderate, three low), and certificate validation and trust roots.
- Remove unused internal compiler helpers and storage, regenerate the checked
  bootstrap, and retain public APIs and legacy bytecode support.
- Validate benchmark candidates against VERSION and measure precompiled CLI
  execution separately from source compilation in report schema 2.

## 4.1.0

- Add process-local persistent live programs with explicit named Information
  registration, transactional host observation, inspection, pause/resume, and
  deletion through the Rust, CLI, and Python worker surfaces.
- Publish each later release's verified source formula to the latest-version
  `oponite/oponite` Homebrew tap after the GitHub Release is public.

## 4.0.0

- Distribute the Rust CLI and VM as the sole Lana engine; retire the C VM,
  C-facing APIs, and standalone C evidence server.
- Add LABC v6 object declarations, checked methods, and task-local classes;
  preserve v1-v5 loading and frozen v1-v2 golden bytecode checks.
- Add finite information, durable dataset history, bounded rules and trees,
  walk-forward evaluation, and immutable information snapshots.
- Route repeated Python calls through a persistent Rust worker with a fresh VM
  per request; port read-only SQLite and localhost HTTP_JSON adapters to Rust.

## 3.0.2

- Reject unresolved dataset predicates and keys; fix self-join locking.
- Validate webhook authorization and receipt transitions before transport;
  disable curl configuration, redirects, retries, and URL expansion.
- Correct CLI JSON escaping and Rust FFI chunk ownership and record headers.
- Add Core matrix, compiler failure, bridge, and C-consumer regressions;
  document the actual supported operation and integration boundaries.

## 3.0.1

- Make the Rust CLI/VM release gates, bytecode fuzzing, execution configuration,
  support matrix, and migration path explicit.
- Harden execution configuration and temporary credential-file handling.
- Keep the C11 v1-v2 reference and native ABI-v1 bridge frozen and supported.

## 3.0.0

- Establish the Rust CLI/VM as the canonical runtime for LABC v1-v5.
- Add LABC v5 Core information distribution and map-refinement support.

## 2.0.0

- Introduce LABC v2, the Rust canonical VM, algebraic data types, evidence, and lazy datasets.
- Add the durable decision pipeline: store, policy, ledger, claims, and effects.
- Add dlopen adapter plugins (SQLite, HTTP/JSON) and a shared runtime for bindings.
- Add four reference applications (sensor fusion, service health, doc router, advisory forecast) with fixtures.
- Add the native bridge pipeline API (`lana_bridge_run_pipeline`) for durable decision execution.
- Add state codec, bytecode codec, and SHA-256 support.
- Add packaging and install verification (`package.sh`, `verify-install.sh`, local-install test).
- Fix release-build test assertions and strict-warning issues across the C runtime.

## 1.1.1

- Preserve the 1.1 evidence lifecycle contract across policy, replay, and
  optional integration boundaries.
- Add an explicit policy helper for requesting more evidence without
  authorizing an effect.
- Prepare the release metadata and validation surface for package distribution.

## 1.0.0

- Establish the single LABC v1 format for Lana 1.0.
- Add insertion-ordered maps, strict JSON, and RFC 4180 CSV host APIs.
- Add relative namespaced modules and source-aware diagnostics.
- Bound task execution with a shared worker scheduler and deterministic child RNG derivation.
- Add project scaffolding, formatting, linting, testing, LSP, and debugger tools.
- Add a precise tracing collector with generational and incremental paths.
- Publish a clean LABC boundary with no pre-release bytecode compatibility.
