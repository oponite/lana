# Migrating to Lana 4.5.1

Three changes can stop a program that ran on 4.5.0:

- `execution.authorize` needs a decision made for that exact webhook. Set the
  policy's `rule_effect` to `"webhook"` and the evaluation's `target` to the
  plan's path. For `plan_webhook("/ok", ...)`, change `target: "webhook"` to
  `target: "/ok"`. Anything else fails with `LANA_ERR_CAPABILITY`.
- Combining a branch result with an unrelated distribution, or two subsets of
  one source that cover different outcomes, fails with
  `LANA_ERR_UNSUPPORTED_OPERATION`. State the relationship with a `joint`.
- Combining uncertain values made in different `fork` tasks fails the same way.
  4.5.0 could treat them as one value.

Results of branches on an uncertain value can differ from 4.5.0, which could
include impossible outcomes. Bytecode is unchanged; no new host IDs.

# Migrating to Lana 4.5.0

- Training step maps are exactly `{epoch, batch, loss}`. Code that read
  `parameters`, `gradient`, or `optimizer_state` from a step should use
  `run.params`, or `resume(run, i).params` for the parameters after step `i`.
- Trained parameters report evidence status `modeled` instead of `exact`.
- `train` with complex or STATE `initial_params` now fails with
  `LANA_ERR_UNSUPPORTED_OPERATION` instead of crashing.
- `resume` after `update` replays the update's own data, so its parameters
  can differ from 4.4.x, which replayed the original data.
- Write `distribution(...)` and `kernel(...)` instead of `core.distribution(...)`
  and `core.kernel(...)`. The old forms warn now and are removed in 4.7.
- Rename variables, parameters, functions, and types that use an information
  word (`sample`, `state`, `evidence`, `kernel`, ...; the full list is in
  `docs/authority/SPEC.md`). They warn now and are errors in 4.7.

Bytecode is unchanged; no new host IDs.

# Migrating to Lana 4.4.1

Nothing that ran on 4.4.0 changes. `evidence` and `assume` labels with spaces
now compile; bytecode is unchanged.

# Migrating to Lana 4.4.0

Nothing that ran on 4.3.0 changes. 4.4.0 adds `read_line()` (D066); bytecode
that calls it fails verification on 4.3.x, so run it with 4.4.0 or later.

# Migrating to Lana 4.3.0

Published bytecode and store encoding are unchanged; old bytecode still loads.
Three changes can stop a program that ran on 4.2.0:

- `gpu_matmul` is retired (D041). Replace `gpu_matmul(a, b, ...)` with
  `matmul(to_device(a, "gpu", token), to_device(b, "gpu", token))`, where
  `token = grant(capability("gpu"), "use")`. Old bytecode that calls host ID 97
  fails with `LANA_ERR_CAPABILITY`.
- A call to an undefined function, or to a name an imported module does not
  export, no longer compiles. Remove or fix the call; it could only fail when
  it ran.
- `sgd(learning_rate)` now means momentum `0`. Write `sgd(learning_rate, 0.9)`
  to keep 4.2.0's training results.

Calling a field name as a function (`params(r)`) is a compile error that names
the field form (`r.params`); it previously failed at run time.

Host IDs 56, 63-66, and 152-159 are retired (D065): `tensor_alloc`,
`tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `store_get_at`,
`store_snapshot`, `store_commit_if`, `adapter_load`, `adapter_fetch`,
`ffi_declare`, `ffi_load`, and `ffi_call`. No compiler emitted them, so only
hand-written bytecode is affected: it still loads, and each call fails with
`LANA_ERR_UNSUPPORTED_OPERATION`. Use the tensor operators for arithmetic.
Lana has no native-library calls. `lana repl` was never available in 3.x or 4.x
and is no longer specified. The Rust-only `lana_runtime::claims` module, the
persistent-state store functions, and unused ledger, policy, and effect
functions are removed from the `lana-runtime` crate.

# Migrating to Lana 4.2.0

Published bytecode and store encoding are unchanged. Decimal exponent literals
(`1e-5`) are new syntax. `sample` on paths from an unweighted guard returns
`LANA_ERR_UNSUPPORTED_OPERATION`; weight the guard to sample its branches.
Oversized bootstrap requests and bytecode files now fail with structured resource errors.
After a store error carrying `durability: "uncertain"`, reopen and inspect the
revision or receipt before retrying. The old handle is closed. Worker errors
preserve the optional `durability` and `path` fields. No effect is retried
automatically. Store journal files must be regular files with a single hard link; symlinks
and shared hard links are rejected.

Benchmark report schema 2 replaces `rust_vm` with `precompiled_cli`. It includes
CLI startup, bytecode loading, and execution, and excludes source compilation.
Historical schema-1 results are not directly comparable for that workload.

# Migrating to Lana 4.0

Lana 4.0 distributes one Rust `lana` executable and its adjacent
`lana-compiler.labc`. The C `lanavm`, C headers, `liblanaruntime`, and native
ABI-v1 bridge are retired. Rebuild pre-release bytecode from source. Published
LABC v1-v5 remains loadable by the Rust CLI.

C ABI callers should use the JSON bridge or the persistent Python `Lana`
worker. Each worker request receives a fresh VM; a process timeout does not
retry an effectful request. Python callers should close `Lana` when done.
C-specific bridge wrappers should be replaced with the JSON response wrapper
in `integrations/lana/bridge.lana`; old wrapper bytecode still runs, but its
result shape is unchanged rather than translated by the retired C facade.

SQLite read-only and localhost HTTP_JSON data adapters run through the Rust
runtime. Lana calls to native libraries remain available through the existing
native-library mechanism. The standalone C evidence HTTP service is retired.
