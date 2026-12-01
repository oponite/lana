# Lana GPU backend: checkpoint and deferred work

Updated 2026-11-19. Restored stash `9e53f7efd91f76ced46b32a1583e35ea7dc5dee0`
with its index state, including unrelated pre-existing staged changes. The original
stash remains retained. Allocation-failure handling and command-completion
failure testing are implemented in the working tree; stop at this checkpoint
before the non-macOS gate.

## Objective and boundaries

Build Lana's own GPU backend while preserving its runtime, tensor semantics,
capability checks and memory accounting. Use Qwen3-30B-A3B as a concrete
operation-coverage reference. Model loading and composition belong in a narrow
acceptance harness, not in the backend itself.

Metal is the first backend. Keep common contracts independent of Metal; Vulkan,
CUDA and HIP implementations are outside the current ten-batch sequence.
Do not introduce PyTorch, MLX, ggml or llama.cpp as runtime dependencies.
Independent reference results are permitted. No training, quantizer, custom
GPU compiler or production serving is in scope.

## Batch 1: functional POC passed; merge-readiness checks remain

Implemented synchronous contiguous FP32 rank-two Metal matmul and ReLU through
Lana's Rust runtime. GPU outputs expose completed shared Metal storage as their
authoritative bytes. Other operations retain their previous execution paths;
this is not general GPU operation coverage.

The real source program in `tests/regression/metal_resident_chain.lana` runs:

```text
upload A, B, C -> matmul(A, B) -> ReLU -> matmul(result, C) -> to_cpu
```

It produces `[[11], [0]]`. Existing staged changes were preserved; new edits
were not committed or broadly staged.

### Recorded verification

- `cargo test --locked -p lana-vm --lib`: 322 passed.
- `cargo clippy --locked -p lana-vm --all-targets -- -D warnings`: passed.
- `cargo build --locked -p lana-cli`: passed.
- `python3 tests/test_metal_resident.py target/debug/lana`: passed, including
  wrong-capability and unsupported F64-transfer rejection.
- `git diff --check` and `cargo fmt --all --check`: passed.
- Instrumented tensor chain: 56 bytes of tensor uploads, nine Metal buffer
  allocations (three inputs, three outputs, three status buffers), three
  dispatches and zero intermediate scalar tensor host reads.
- Unit/odd/empty dimensions, zero inner dimension, invalid shapes, mixed devices,
  ReLU special values, alias/view lifetime, repeated cleanup, memory-budget
  rejection and injected pre-submission failure were checked.

These are results from the tested working tree, not a release qualification.
The counters measure software calls, not hardware bus traffic. The hardware was
an Apple M4 Pro with 48 GiB system memory.

Boundary testing found a zero-byte Metal allocation abort. Empty resident
allocations now have a charged four-byte backing allocation. Explicit readback
also no longer overwrites a packed view with its whole base Metal buffer.

### Remaining batch-1 gates: next work on resume

Completed 2026-11-19: all buffer allocations in `metal.rs` now use a checked
nullable Objective-C pointer before constructing a Rust buffer owner. No new
dependency was needed. Injected null results cover upload, resident output/status
and all four legacy matmul allocations; tests assert errors, no partial published
output, restored heap accounting and successful subsequent execution. Errors
retain the existing `UnsupportedOperation` mapping; physical driver exhaustion
was not attempted.

Verification: 323 VM library tests passed; Clippy with warnings denied, CLI build,
source Metal regression (including capability/dtype rejection), diff and format
checks passed. These results supersede the earlier 322-test count for this
working candidate only.

Completed 2026-11-19: both Metal dispatch paths now accept only the completed
command status. A test-only, one-shot thread-local probe injects a failure status
after real submission and completion. Repeated resident matmul, ReLU and explicit
GPU matmul failures return `UnsupportedOperation`, preserve inputs and restore
heap accounting. The legacy destination sentinel remains unchanged on failure.
Owner-release checks and successful subsequent execution pass. An assembled VM
program verifies error propagation without publishing a tensor result, then
succeeds in a fresh VM. These checks establish software ownership/accounting
cleanup, not physical driver allocation release or recovery from real device loss.

Verification: 325 VM library tests passed; Clippy with warnings denied, CLI build,
source Metal regression (including capability/dtype rejection), diff and format
checks passed. Logs: `/tmp/lana-completion-all-tests.log`,
`/tmp/lana-completion-clippy.log`, `/tmp/lana-completion-build.log`.
This supersedes the 323-test count for the current working candidate.

Completed 2026-11-19: non-macOS build and CPU tests. The runner is a local Docker
container, image `rust:1.98.1-bookworm` (linux/amd64, emulated on the M4 Pro).
The working tree was mounted read-only. The run was offline against the host
crate cache. No tool or image was installed.

- `cargo test --locked --offline -p lana-vm --lib` on `Linux x86_64`, rustc
  1.98.1: 319 passed, 0 failed. The difference from 325 is exactly the six
  `target_os = "macos"` Metal tests (five in `tensor.rs` `resident_tests` and
  `vm.rs` `metal_completion_failure_reaches_vm`).
- `RUSTFLAGS="-D warnings" cargo check --locked --offline -p lana-vm --all-targets`
  on Linux: passed. The non-macOS `metal.rs`/`backend.rs` stubs compile with no
  dead-code or unused warnings.
- `cargo build --locked --offline -p lana-cli` on Linux: passed.
- Clippy was not run on Linux because the image has no clippy component.
- `cargo check -p lana-vm --target wasm32-unknown-unknown` on the host
  with rustup's `rustc` passed with four dead-code warnings: FFI items at
  `vm.rs` (`FfiSignature` fields, `FfiError`, `ffi_validate_args`,
  `ffi_result_map`). They are present at HEAD and are not GPU changes.
  Homebrew's `cargo`/`rustc` come first on `PATH` and have no wasm32 std.

No portability regression was found, so no code changed. Gaps: the run used
an emulated x86_64 Linux. No native Linux-aarch64 or Windows run was done, and
no Linux Clippy run. Logs (temporary) are in the session scratchpad:
`linux-vm-tests.log` and `linux-clippy.log`.

Completed 2026-11-19: checked queue, command-buffer and encoder creation. The
SDK headers declare `newCommandQueue`, `commandBuffer` and
`computeCommandEncoder` as `nullable`. The `metal` 0.29 binding returns
non-null Rust types without a check, which is undefined behavior on nil. A crash
from this was never observed. `checked_queue`, `checked_command` and
`checked_encoder` in `metal.rs` read the raw pointer before they construct the
Rust type. They replace the six call sites in the resident and legacy `sgemm`
paths. Failure maps to the existing `UnsupportedOperation`. The test-only
one-shot `FAIL_CREATION` probe returns nil without a call to Metal.
`resident_driver_creation_failure_is_recoverable` injects nil at each creation
step. It covers resident matmul, ReLU, explicit GPU matmul and legacy `sgemm`.
It asserts the error, no submission (unchanged completion count), restored heap
accounting, an unchanged input and legacy destination, owner release, and
successful subsequent execution.

Verification on the M4 Pro: 326 VM library tests passed. Clippy with warnings
denied, the CLI build, `tests/test_metal_resident.py`, `cargo fmt --all
--check` and `git diff --check` passed. A fresh Linux x86_64 container check
with warnings denied passed. This supersedes the 325-test count. Physical
driver nil returns were not produced.

1. ~~Verify a non-macOS build and CPU tests.~~ Done; see above.
2. ~~Inspect the final diff and rerun affected checks.~~ Review questions
   closed 2026-11-20: the view/clone audit fixed one regression, and the
   VM-level counters match the tensor-level ones (see `handoff.md`, items 7 and
   8). 328 VM tests passed. Merge readiness is not claimed.

Do not deliberately exhaust this working machine. Physical GPU exhaustion and
actual device loss belong to later controlled hardware qualification. Record a
small bounded performance baseline after correctness; no speedup is claimed.
Pipeline/queue reuse and removing temporary host output allocation remain
optimization work. No full release suite has been run for this change.

## Remaining batches

### 2. Freeze operation, layout and precision contracts

Inspect metadata for the exact quantized checkpoint before choosing its encoding.
Inventory every tensor storage type, scale/packing layout, shape convention,
accumulation rule, numerical tolerance and unsupported-operation behavior.
Q4_K_M is a candidate, not an accepted single encoding. Do not download the full
checkpoint for this inventory.

Gate: every required operation and stored dtype has a defined contract and an
independent reference-test method. Stop.

#### Slice 1 done 2026-11-20: checkpoint and stored-format contract

Chosen by the user 2026-11-20 over MLX 4-bit and GGUF Q4_K_M. Evidence came
from file headers and KB-sized range reads only; no weights were downloaded.

- Checkpoint: `Qwen/Qwen3-30B-A3B-GPTQ-Int4`, revision
  `9b534e4318b7ebc3c961a839f13eb18b1833f441`, Apache-2.0. A single
  `model.safetensors` of 16,933,256,392 bytes: an 8-byte length, a
  9,080,000-byte JSON header, then 16,924,176,384 payload bytes with no
  trailing data. It contains 74,739 tensors. The header metadata reads
  `auto_gptq_version 0.8.0.dev0`, `gptq_checkpoint_format gptq`, bits 4,
  group 128, `desc_act False`. The config also says `sym: true` and
  `torch_dtype: float16`.
- Independent reference: the BF16 original `Qwen/Qwen3-30B-A3B` at
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. This is the same revision as the
  model requirements below.

Stored tensors (L = 0..47, E = 0..127; `in`/`out` follow PyTorch `Linear`):

| Tensor | Dtype | Shape |
|---|---|---|
| `model.embed_tokens.weight`, `lm_head.weight` | F16 | [151936, 2048] |
| `model.norm.weight`, `layers.L.{input,post_attention}_layernorm.weight` | F16 | [2048] |
| `layers.L.self_attn.{q,k}_norm.weight` | F16 | [128] |
| `layers.L.mlp.gate.weight` (router, unquantized) | F16 | [128, 2048] |
| quantized `qweight` | I32 | [in/8, out] |
| quantized `qzeros` | I32 | [in/128, out/8] |
| quantized `scales` | F16 | [in/128, out] |
| quantized `g_idx` | I32 | [in] |

Quantized linears and their (in, out): `q_proj` (2048, 4096), `k_proj` and
`v_proj` (2048, 512), `o_proj` (4096, 2048). Each expert also has
`mlp.experts.E.gate_proj` and `up_proj` (2048, 768) and `down_proj`
(768, 2048). Experts are separate tensors, not stacked. There are no linear
biases.

Decode contract (little-endian):

1. In `qweight[r, o]`, nibble `j` (bits `4j..4j+3`, unsigned) holds `q[8r+j, o]`.
2. In `qzeros[g, c]`, nibble `j` holds `z[g, 8c+j]`.
3. The group of input row `i` is `g = i / 128`. The loader must check that
   `g_idx[i] == i / 128` for every tensor and reject any other value.
4. `W[o, i] = f32(scales[g, o]) * (q[i, o] - (z[g, o] + 1))`. The `+ 1` is
   GPTQ checkpoint-format v1 storage. With `sym: true`, every `qzeros` word must be
   `0x77777777`, so the effective zero is 8. The loader rejects other values.
5. The loader also rejects non-finite scales and any shape or dtype that
   differs from the table.

Evidence:
- `g_idx == i / 128` and `qzeros == 0x77777777` in 39 of 39 sampled tensors:
  attention and three random experts × three projections in layers 0, 23 and 47.
- A decode of layer 0 `q_proj`, group 0, outputs 0..63, compared with BF16:
  with `+ 1` the largest error is 0.0103, which is 0.795 quantization steps,
  and the correlation is 0.984. Without `+ 1` the largest error is 1.795 steps,
  a systematic one-step offset. Errors above 0.5 steps are expected from GPTQ
  error compensation.
- These are samples. Batch 9's loader must check every tensor.

#### Slice 2 done 2026-11-20: precision and operation contracts

The user adopted this precision policy on 2026-11-20:

| Item | Contract |
|---|---|
| Stored weights | As checkpointed: GPTQ 4-bit with F16 scales; F16 norms, router, embeddings and `lm_head` |
| Activations, residual stream, logits | F32 |
| Accumulation | F32 |
| KV cache | F16, rounded to nearest-even; overflow is rejected (below) |
| Correctness reference | Independent CPU implementation in F64 on the same decoded GPTQ weights |
| Quality cross-check only | BF16 original (pinned above); never used to judge backend correctness |

Reference semantics come from the pinned transformers v4.51.3
`modeling_qwen3_moe.py`. All kernels compile with fast math disabled.

| Operation | Contract |
|---|---|
| Embedding gather | `gather(table, ids, 0)`, then `cast(rows, "f32")`. A non-integer id fails with `InvalidParameters`; an id outside `[-151936, 151936)` fails with `Key`, as on the host (corrected 2026-11-21: this row said `InvalidParameters` for both). The F16-to-F32 conversion is exact. |
| RMSNorm (`input`, `post_attention`, final) | `y = w * x / sqrt(mean(x^2) + 1e-6)` over width 2048. Sums in F32, F16 `w` converted exactly. |
| q/k norm | The same RMSNorm over each 128-wide head, applied after projection and before RoPE. |
| Quantized matmul | `y[o] = sum_i x[i] * W[o, i]`, with `W` decoded by the slice-1 rule. The decoded weight is exact in F32, because an F16 scale times an integer in [-8, 7] fits in 24 bits. Sums in F32. Matrix-vector and multi-token forms. |
| Dense F16-weight matmul | Router `[128, 2048]` and `lm_head` `[151936, 2048]`: F16 weight × F32 input, summed in F32. |
| RoPE | Half-split pairing: element `i` pairs with `i + 64`, not interleaved (`rotate_half`). `inv_freq[i] = 1e6^(-2i/128)` for `i < 64`. The angle is `pos * inv_freq[i mod 64]`. Lana computes angles and cos/sin in F64 on the CPU and rounds the table to F32. transformers computes angles in F32, so cross-checks at large positions differ slightly; that is expected. Position must be `< 40960`, otherwise `InvalidParameters`. (Revised 2026-11-21, D042: the `rope` built-in accepts integer positions up to 2^24 - 1; the 40,960 limit is Qwen policy and belongs to the harness.) |
| Attention | Causal grouped-query attention: query head `h` uses KV head `h / 8`. Scores are `q·k * 128^-0.5`, summed in F32. Masked positions are excluded rather than set to `-inf`. Softmax subtracts the row maximum, then `sum p * v` in F32. (Implemented as the `attention` built-in, D042; the host sums in f64, Metal in f32 chunks of 256 keys.) |
| KV cache | Stores K after norm and RoPE, and V after projection, as F16. A value with `abs > 65504` or a non-finite value is rejected (`InvalidParameters`) and never stored as infinity. A full cache is `Limit`. Writes are never partial. (Revised 2026-11-21, D042: the cache is an immutable tensor grown by `concat`, so writes are never partial by construction. The range and capacity checks are harness policy, checked before the cast: in `tests/test_kv_cache.py` they report `overflow` and `limit`, and a non-finite value fails the range check with `InvalidParameters`.) |
| Router | Logits are F32; softmax over 128 in F32. Top-8 order: value descending, then lower expert index on ties. `torch.topk` leaves tie order unspecified, so this rule is Lana's own. Renormalize by the sum of the 8 selected weights. (Revised 2026-11-22, D043: select on the logits with `topk(logits, 8)`, then `softmax` the 8 selected logits. This equals softmax-then-renormalize (`norm_topk_prob: true` in the pinned config) and avoids ties created by softmax rounding. Near-ties may select different experts on CPU and Metal.) |
| Expert MLP | `down(silu(gate(x)) * up(x))`, with `silu(v) = v / (1 + exp(-v))` in F32. |
| MoE combine | `sum_k weight[k] * expert_k(x)` in F32, in rank order `k = 0..7`. |
| Residual add | F32 elementwise. |

Shared rules:

- **Rejection:** shape, dtype, device and index errors are rejected before
  submission, using the existing error kinds. Resident operations use the same
  error rules as the host path for the same operation, so whether a call
  succeeds never depends on the device. Unary math (`exp`, `log`, `sqrt`,
  `relu`) rejects a non-finite result, as the host path does. Elementwise
  arithmetic and matmul publish IEEE infinity and NaN, as the host path does.
  The KV-cache overflow rejection above is a rule for a new operation, not an
  exception to this one. (Corrected 2026-11-21. The earlier text said every
  resident operation rejects non-finite results; batch 1 never did that for
  matmul.)
- **Subnormals (measured 2026-11-21):** Metal F32 kernels on the M4 Pro flush
  subnormal operands and results to signed zero, even with fast math off. The
  host path keeps them. Resident F32 results therefore equal
  `ftz(op(ftz(a), ftz(b)))`, where `ftz` maps a subnormal to a zero of the same
  sign. Values differ from the host only when a subnormal is involved; error
  behavior never differs. For example, division rejects only a true `+0` or
  `-0` divisor, checked bitwise, and a subnormal divisor gives the flushed IEEE
  result. Batch-1 ReLU and matmul follow the same hardware rule but have no
  subnormal test.
- **Tolerance:** compare the GPU result with the F64 reference on identical
  inputs.
  - Sums of length `K`: `abs(gpu - ref) <= K * 2^-24 * sum(abs(terms)) + tiny`.
    This bound comes from the sum of absolute terms, so cancellation cannot make
    the test flaky.
  - Elementwise operations without transcendentals: bit-exact under the
    subnormal rule above. Measured for `+ − × ÷`, so division is correctly
    rounded.
  - Operations with `exp` or `rsqrt` (softmax, SiLU, RMSNorm): batch 3 measures
    the Metal error with fast math off against F64, records the bound here, and
    then freezes it. Frozen in batch 3, slice 3: `exp` 2 ulp, `sqrt` 0.5 ulp.
    Bounds for softmax and RMSNorm are derived from these in slices 5 and 7.
- **Reference method:**
  - An independent CPU program decodes GPTQ from the raw safetensors bytes and
    implements each operation in F64, following the pinned transformers code
    line by line.
  - It shares no code with the backend.
  - It needs numpy, outside the backend and test-only. Adding numpy to the
    repository tests needs confirmation first.

Found while writing this: `metal.rs` `pipeline()`, the legacy `gpu_matmul`
`sgemm`, compiles with default options, which means fast math is on. The
resident path turns fast math off. Batch 3 must make both paths disable it
before any transcendental kernel lands.

#### Slice 3 done 2026-11-20: decisions that close batch 2

The user approved both on 2026-11-20.

- **Stacked expert layout.** For each layer and each projection (gate, up,
  down), the loader copies the 128 experts' `qweight` into one resident buffer
  `[128, in/8, out]`, with expert `E` at slot `E`. It does the same for
  `scales`, `[128, in/128, out]`. The bytes are copied as they are: no decoding
  and no growth. Each buffer is one charged allocation. `qzeros` and `g_idx` are
  checked against the slice-1 rules and then not kept resident: the zero is the
  constant 8, and the group is `i / 128`. Expert kernels take the stacked buffer
  plus the selected slot indices.
- **numpy as the reference dependency.** numpy is allowed in test-only
  reference scripts and is never a runtime dependency. Tests that need it
  report a skip when it is missing, rather than passing.

Batch 2 gate: every operation and stored dtype now has a contract and an
independent reference method. Two tolerance bounds are still open: the
transcendental ones, which batch 3 measures and freezes. Stop.

### 3. Basic resident numerical operations

Implement the agreed forms of elementwise arithmetic, reductions, RMSNorm,
SiLU, softmax, gather and layout handling. Reuse host validation.

Gate: CPU/reference equivalence, numerical extremes, bounds and error tests,
resident outputs and allocation cleanup. Stop.

#### Batch 3 progress

Slice 1 done 2026-11-21: `metal.rs` now has a single shader compile site,
`library()`, with fast math disabled. Both the resident path and the legacy
`pipeline()` (`gpu_matmul` `sgemm`) use it; before this, the legacy path ran
with Metal's default fast math on. There is no behavior test: fast math does not
change matmul or ReLU results reliably enough to detect. The guarantee is
structural, because there is now one compile site. 328 VM tests, Clippy, the CLI
build, the Metal regression, and the fmt and diff checks passed.

Route: batch 3 makes existing tensor host calls resident and adds no new
operation. That avoids a SPEC change. RMSNorm and SiLU are built from existing
calls: `tensor_mul`, `tensor_mean`, `tensor_add`, `tensor_sqrt`, `tensor_div`,
`tensor_exp` and `tensor_sub`. A fused RMSNorm or SiLU would be a new operation;
it would change `docs/authority/SPEC.md` first and is deferred. Each slice below
covers contiguous F32 inputs. Anything else keeps its current CPU path.

| Slice | Content | Gate |
|---|---|---|
| 2 | Resident `add`, `sub`, `mul`, `div`, including the broadcasts RMSNorm needs (`[T,2048]` with `[2048]` and with `[T,1]`) | Bit-exact against the CPU F32 path; shape and broadcast errors; zero reads |
| 3 | Resident `exp` and `sqrt`; measure the largest ulp error against F64 and freeze the bound | Recorded bound; special values |
| 4 | Resident `sum`, `mean` and `max` along the last axis | `K * 2^-24 * sum(abs)` bound; empty axes; NaN |
| 5 | Resident `softmax` along the last axis | Bound from slice 3; rows with a large range; one-element rows |
| 6 | Resident `gather` of rows from an F16 table: the first non-F32 Metal dtype | Exact F16-to-F32; out-of-range ids rejected |
| 7 | Composed RMSNorm and SiLU in Lana source, checked by the first numpy F64 reference script | Agreement within the frozen bounds; residency counters |

Slice 2 done 2026-11-21: resident `add`, `sub`, `mul` and `div`.
- **Implementation:**
  - `tensor_elementwise` dispatches one `resident_binary` kernel when both F32
    operands have a Metal buffer.
  - NumPy broadcasting and view strides and offsets go to the kernel as a u32
    parameter block.
  - Views or outputs too large for u32 indices keep the host path.
  - `ResidentBuffer::compute` now takes an `Op` (`Matmul`, `Relu` or `Binary`).
    It proves every view index stays inside its buffer before dispatch.
  - `finite` was renamed `ok`, because it now also means "no zero divisor".
- **Test:** `resident_elementwise_matches_cpu_bits` uses random F32 bit
  patterns, which include subnormals, NaN and infinity. It covers:
  - shapes `[3,5]x[3,5]`, `[4,2048]x[2048]`, `[4,2048]x[4,1]`,
    `[2,1,3]x[4,1]`, 0-D x `[3]`, and empty `[0,3]x[3]`;
  - a transposed view;
  - `+0` and `-0` divisors (`InvalidParameters`, heap restored);
  - a broadcast mismatch (rejected with no dispatch).
- **Checks:**
  - The host path equals the correctly rounded F32 operation.
  - Metal equals the subnormal (FTZ) model bit for bit.
  - There are zero host reads, one dispatch per non-empty operation, and Metal
    storage for the results.
- **Results:**
  - macOS: 329 VM tests, Clippy, the CLI build, the Metal regression, and the
    fmt and diff checks passed.
  - Linux x86_64 (Docker `rust:1.98.1-bookworm`, emulated, repository mounted
    read-only): the warnings-denied `--all-targets` check passed and 319 of 319
    tests passed (329 minus 10 macOS-only Metal tests).
  - `Op` allows `dead_code` off macOS, because the stub never reads its fields.
- **SPEC gap:** closed in slice 2b.
- **Not added:** tensor-scalar operations (`tensor_elementwise_scalar`), which
  RMSNorm's `+ eps` and SiLU's `1 + exp(-x)` need. The host path computes
  `f32 value op f64 scalar` without first rounding the scalar to the tensor
  dtype. Its doc comment and SPEC ("A scalar adopts the tensor dtype") say it
  should round first. Fixing the host path and making scalar operations resident
  is proposed as slice 2b.
- **Host bug found (existing behavior, not GPU):** `vm.rs` around line 13636
  sends `number op tensor` to `tensor_elementwise_scalar(t, s, op)`, which
  computes `tensor op number`. Reproduced from source on 2026-11-21:
  `1 - tensor([1, 4])` printed `[0, 3]` (correct: `[0, -3]`), and
  `8 / tensor([1, 4])` printed `[0.125, 0.5]` (correct: `[8, 2]`). Addition and
  multiplication are unaffected. SiLU written as `0 - x` would be wrong. This
  is proposed as part of slice 2b.

Slice 2b done 2026-11-21: SPEC note, host scalar fixes, and resident
tensor-scalar operations. Approved by the user.
- **SPEC:** `docs/authority/SPEC.md` (tensor device paragraph) now states the
  Metal f32 subnormal flush. Apart from device availability and resource
  failures, a Metal operation fails exactly when the CPU one does. A zero
  divisor means only `+0` or `-0`. The ledger records this as D037.
- **Host fixes in `tensor_elementwise_scalar`:**
  - It takes a new `scalar_left` flag. `number - tensor` and `number / tensor`
    now compute `s op v`; before, they computed `v op s`.
  - In the complex case, the scalar acts as `(s, 0)` and uses the
    tensor-tensor formulas.
  - The scalar is rounded to the tensor dtype (f32, f16 or bf16) first, as
    SPEC says. f64 and complex are unchanged.
- **Resident:** an F32 tensor with a Metal buffer runs through
  `resident_binary`, with the scalar uploaded as a 4-byte 0-D tensor. This
  shortcut is marked in the code; a kernel constant would avoid the upload.
- **Tests:**
  - `scalar_operand_order_and_dtype_rounding` (host, every platform) checks
    operand order for all four operations, a zero element divisor, the complex
    number-on-left case, and tie-breaking rounding for f32, f16 and bf16.
    A mutation check confirmed it fails when the rounding is removed. The
    first version used a `2^-60` nudge, which vanishes in f64 next to 1.0, so
    it passed without the fix; it now uses `2^-50`.
  - `resident_elementwise_matches_cpu_bits` now also covers 5 scalars × 4
    operations × both sides, compared with the host path under the subnormal
    model, with zero host reads.
  - New source fixture `tests/regression/tensor_scalar_operand_order.lana`,
    registered as `native_tensor_scalar_operand_order`.
- **Results:** 330 VM tests, Clippy, the Metal regression, and the fmt and
  diff checks passed. `python3 tools/build.py build` and
  `python3 tests/run.py --no-build` passed 164 of 164, including
  `native_tensor_scalar_operand_order`, `metal_resident_chain` and the
  bootstrap checks.

Slice 3 done 2026-11-21: resident `exp` and `sqrt`, with frozen error bounds.
- **Implementation:** `resident_relu` became `resident_unary`, which takes the
  `tensor_unary_math` code (0 `exp`, 2 `sqrt`, 3 `relu`) and uses
  `precise::exp` and `precise::sqrt`. `Op::Relu(n)` became `Op::Unary(code, n)`.
  `log` (code 1) stays on the host until its bound is measured.
- **Rejections match the host:**
  - The host checks `exp` in f64, so it rejects only NaN and inputs above
    `709.78265` (f32 bits `0x44317217`, the largest f32 with a finite f64
    `exp`). For F32 inputs from about 88.72 to that limit, the f32 result
    overflows and the host publishes `inf`. The kernel does the same.
  - `sqrt` rejects NaN, `+inf` and any negative value other than `-0`. The
    kernel tests the sign bitwise, because FTZ would turn a negative subnormal
    into `-0`, which the host accepts.
- **Measured error against f64 (Apple M4 Pro, fast math off):** `exp` 1.52 ulp
  at its worst (input `-7.44e-7`, result just below 1); `sqrt` 0.49999998 ulp,
  meaning correctly rounded. A one-off sweep 16 times denser (16.8 million
  points from -87 to 88.7) found the same worst case.
- **Frozen bounds:** `exp` 2 ulp and `sqrt` 0.5 ulp, excluding subnormal
  inputs and results (the D037 rule). These are measured on one GPU, not an
  Apple guarantee; another GPU that exceeds them fails the test.
- **Test:** `resident_exp_sqrt_ulp_bound_and_special_values`:
  - Sweep: about 2 million inputs, a jittered stride over all f32 bit patterns
    plus a uniform grid over -87 to 88.7.
  - The host equals the correctly rounded f64 result.
  - Metal is within the bound. Subnormal results flush. Results above
    `f32::MAX` are `inf` or `f32::MAX`.
  - Zero host reads, one dispatch, Metal storage.
  - 14 special values per operation (NaN, ±inf, ±0, ±subnormal,
    `-f32::MIN_POSITIVE`, -1, 4, 89, -200, the `exp` limit and the next f32)
    give the same success or error on both devices, with the heap restored
    after each error.
- **Mutation checks:** each one failed the test, and each file was restored and
  verified with `cmp`:
  - `exp` limit removed (only `+inf` rejected): caught at `709.7827`.
  - `exp` limit replaced by `isinf`: caught at `-inf`.
  - The bitwise `sqrt` sign test replaced by `v < 0`: caught at the negative
    subnormal.
- **Results:** 331 VM tests, Clippy with warnings denied, the CLI build, the
  Metal regression, and the fmt and diff checks passed.
  `python3 tools/build.py build` and `python3 tests/run.py --no-build` passed
  164 of 164.
- **Existing host behavior, unchanged:** the shared rule above says unary math
  rejects a non-finite result. For F32 `exp` this is true only for the f64
  value, so F32 `exp(89)` publishes `inf`. Both devices agree. Whether to
  reject after rounding is a semantic decision that is not part of this slice.
  For SiLU it is harmless: `exp(-v)` gives `inf` only for `v < -88.7`, and then
  `v / (1 + inf)` is `-0`.

Slice 4 done 2026-11-21: resident `sum`, `mean`, `max` and `min` along the
last axis.
- **Route:** `tensor_reduce_axis` dispatches `resident_reduce` when the axis is
  the last one and the input is a contiguous F32 tensor with a Metal buffer.
  Other axes, views and full reductions keep the host path. A full reduction
  returns a number, which needs a host read anyway. `min` is included because
  it is the same kernel.
- **Kernel:** one group of 256 threads per row. Each thread walks its strided
  share of the row, then the group combines the results in a tree.
  - `sum` and `mean` take two passes. The first finds the largest magnitude in
    the row; the second adds terms scaled below 2 with exact `ldexp`, then
    scales back. A partial sum therefore cannot overflow unless the true
    result does: `[3e38, 3e38, -3e38]` gives `3e38`, as on the host.
  - Any NaN or infinity in the input fails, as on the host. An empty axis fails
    for `mean`, `max` and `min` and gives zeros for `sum`, before any dispatch.
- **Values differ from the host (no f64 on Apple GPUs):**
  - The host adds in f64 and rounds once. Metal adds in f32. Measured error
    against f64 (on flushed inputs) stays within
    `(K+1) * 2^-24 * sum(abs) / divisor + 2^-24 * |ref| + f32::MIN_POSITIVE`.
    The divisor is 1 for `sum` and `K` for `mean`.
  - Ordinary rows reached at most 0.094 of the bound. The only row above that
    (0.57) has a subnormal mean, which flushes to 0; the `MIN_POSITIVE` term
    covers it.
  - `max` and `min`: Metal compares flushed values but returns an input element
    unchanged. The result is always an element of the row and is the extreme
    after flushing. It differs from the host only when subnormals tie, or in
    the sign of a zero when both `+0` and `-0` are present.
- **Test:** `resident_last_axis_reductions_within_bound`:
  - Shapes `[4,2048]`, `[5,1000]`, `[2,3,7]`, `[7]` (to rank 0), `[3,1]`,
    `[1,70000]` and `[0,5]`.
  - Rows for overflow, tiny and subnormal values.
  - All four operations, with zero host reads, one dispatch for a non-empty
    output, and Metal storage.
  - Empty axis `[3,0]`; NaN, `+inf` and `-inf` placed in the second row, in the
    second 256-element stride; the heap restored after each error; and a
    non-last axis that stays bit-exact on the host path.
- **Mutation checks:** each one failed the test, and the kernel was restored and
  verified with `cmp`:
  - Scaling removed: caught by the `f32::MAX` row's mean.
  - The non-finite status store removed: caught by the error rows.
  - The tree started at 64 instead of 128: caught by the `[4,2048]` sums.
- **Results:** 332 VM tests, Clippy with warnings denied, the CLI build, the
  Metal regression, and the fmt and diff checks passed. The build and
  `tests/run.py --no-build` passed 164 of 164.
- **SPEC gap (open):** SPEC says Metal and CPU values "may differ where a
  subnormal is involved". Values also differ by rounding: resident `exp` by up
  to 2 ulp (slice 3), resident sums by the bound above, and the batch-1 matmul
  also accumulates in f32. Error behavior is unaffected. Closed 2026-11-21:
  the user approved the SPEC sentence, recorded as D038.

Slice 5 done 2026-11-21: resident `softmax` along the last axis.
- **Route:** `tensor_softmax_like` dispatches `resident_reduce` with code 4
  when the axis is the last one and the input is a contiguous F32 tensor with a
  Metal buffer. `logsumexp` needs `log`, which is not yet measured, so it stays
  on the host, as do other axes and views.
- **Kernel:** one group of 256 threads per row, in three passes: the row
  maximum, the sum of `precise::exp(x - max)`, then each element written as
  `exp(x - max) / total`.
- **Rejections match the host:** a row fails if it contains NaN or `+inf`, or
  if every entry is `-inf`. Other `-inf` entries are accepted and give 0. An
  empty axis fails before dispatch.
- **Bound,** from slice 3, for each element against f64 on flushed inputs:
  `p * (e(d) + S + 2u) + 2 * f32::MIN_POSITIVE`, where:
  - `u = 2^-24`;
  - `d = x - max`;
  - `e(d) = (|d| + 4) u`: `x - max` rounded in f32, plus the 2-ulp `exp`;
  - `S = sum(p_t e(d_t)) + (K + 1) u` is the relative error of the total.
- **Measured:** results at least `2 * MIN_POSITIVE` reached at most 0.47 of the
  bound. Results just below the smallest normal f32 flush to 0, and the
  `2 * MIN_POSITIVE` term covers them: they reached 0.98 of the bound, which is
  why the term is twice `MIN_POSITIVE`. One-element rows give exactly 1.
- **Test:** `resident_softmax_last_axis_within_bound`:
  - Shapes `[4,2048]` (values within ±60, so outputs reach the subnormal range),
    `[5,1000]`, `[2,3,7]`, `[7]`, `[3,1]` and `[1,70000]`.
  - Rows with a wide range, `-inf` entries, ties and subnormal inputs.
  - Zero host reads, one dispatch, Metal storage.
  - NaN, `+inf` and all-`-inf` rows fail on both devices with the heap
    restored. An empty axis fails with no dispatch. A non-last axis and
    `logsumexp` stay bit-exact on the host path.
- **Mutation checks:** caught when the max subtraction is removed, when `-inf`
  entries are rejected, and when the all-`-inf` rejection is removed. Not
  caught: replacing `precise::exp` with `fast::exp` (0.71 of the bound). The
  bound comes from worst-case analysis, not a tight measurement. The slice-3
  test pins `exp` accuracy.
- **Results:** 333 VM tests, Clippy with warnings denied, the CLI build, the
  Metal regression, and the fmt and diff checks passed. The build and
  `tests/run.py --no-build` passed 164 of 164.

Slice 6 done 2026-11-21: resident `gather` along axis 0 and resident
F16-to-F32 `cast`.
- **Semantics found:** the host `gather` keeps the table dtype, so an F16
  embedding needs `gather` and then `cast(rows, "f32")`. Both are now
  resident. The batch-2 contract row was corrected: an out-of-range id is
  `Key`, not `InvalidParameters`.
- **`resident_gather`:**
  - Copies rows as 16-bit words, so F16 and F32 tables are bit-exact.
  - Route: axis 0, a contiguous F16 or F32 table with at most `2^24` rows,
    contiguous F32 ids (fewer than `2^30`) and an output that fits u32
    indices. Anything else keeps the host path.
  - Errors match the host, including which one is reported. A non-integer id
    (NaN, infinity, a fraction, or a subnormal checked bitwise, since FTZ
    would read it as id 0) is `InvalidParameters`. An id outside
    `[-rows, rows)` is `Key`. The host stops at the first bad id. The kernel
    keeps the lowest position with `atomic_fetch_max` on `(2^30 - r) << 1 | kind`.
  - With an empty output the host never inspects ids, so nothing is dispatched
    and nothing fails. An empty table with a non-empty output fails with `Key`.
- **`ResidentBuffer.ok`** became `status: u32`: an odd code is
  `InvalidParameters` and an even nonzero code is `Key`. `resident_result`
  gives a gather result the table dtype; every other kernel writes F32.
- **`resident_cast_f16_f32`:** `float(half)`. All 65,536 F16 bit patterns,
  including subnormals, match the host bit for bit, except NaN payloads.
- **NaN payloads:** the host `gather` and `cast` round-trip through f64 and
  rewrite F16 NaN payloads to `0x7e00`. Metal keeps the original bits. Every
  non-NaN value matches bit for bit; NaN results are NaN on both devices.
- **Test:** `resident_gather_and_f16_cast_are_exact`:
  - Tables `[1000,96]` F16, `[50,7]` F32, a 1-D `[10]` F16 and `[3,2,5]` F16,
    with negative ids, `-0` and repeated ids; rank-2 ids give `[2,3,4]`.
  - The embedding chain (gather, then cast) with zero host reads.
  - 9 error cases, including mixed bad ids at positions 300 and 700 in both
    orders, with the heap restored.
  - An empty output with bad ids (no error) and an empty table (`Key`).
- **Mutation checks:** caught when the subnormal-id check is removed, when the
  error priority is reversed (the highest position wins), and when negative-id
  wrapping is removed.
- **Results:** 334 VM tests, Clippy with warnings denied, the CLI build, the
  Metal regression, and the fmt and diff checks passed. The build and
  `tests/run.py --no-build` passed 164 of 164.

Slice 7 done 2026-11-21: RMSNorm and SiLU composed in Lana source, checked
against numpy f64.
- **Resident `reshape`:** a contiguous Metal tensor now reshapes by sharing its
  buffer (`Tensor::view` with contiguous strides). Before, `reshape` copied
  element by element through host reads. RMSNorm needs it, because `mean`
  along the last axis gives `[T]` and broadcasting needs `[T, 1]`.
- **Composition:**
  - RMSNorm:
    `x / sqrt(reshape(mean(x * x, -1), [T, 1]) + 0.000001) * cast(w, "f32")`,
    with an F16 `w`.
  - SiLU times up: `gate / (1 + exp(0 - gate)) * up`.
- **Residency test (Rust):** `resident_rmsnorm_silu_composition_stays_resident`
  runs the same composition at `[3,2048]` and `[3,768]` through the tensor
  functions. Result: zero host reads, exactly 12 dispatches, 12 upload bytes
  (three 4-byte scalars), and `reshape` sharing the `mean` buffer.
- **Reference script:** `tests/test_metal_rmsnorm_silu.py`, registered as
  `metal_rmsnorm_silu`:
  - Runs the composition from Lana source through the CLI. It skips without
    macOS or numpy.
  - Inputs come from an integer formula evaluated identically in Lana and numpy
    (exact in f64). Large literals hit the compiler's 256-register limit for
    `main`, and literals have no exponent form.
  - It prints the inputs back and requires bit equality with numpy. Twelve
    printed significant digits recover every f32 exactly.
  - Bounds against numpy f64, with `u = 2^-24`:
    - RMSNorm: `(K/2 + 6) u |ref| + 2 * MIN_POSITIVE`. Measured: 0.0029 of the
      bound, because the derivation assumes worst-case summation and the tree
      sum is much better.
    - SiLU times up: `8u |ref| + 2 * MIN_POSITIVE`. Measured: 0.38 of the
      bound.
- **Mutation checks:**
  - A non-resident `reshape` is caught by the Rust test (3 reads).
  - `fast::exp` is caught by the numpy script (SiLU over the bound).
  - `fast::sqrt` is not caught there: RMSNorm uses only one `sqrt` per row and
    the bound is loose. The slice-3 test catches it (1.69 ulp against 0.5).
    Each layer pins what the other cannot.
- **Results:** 335 VM tests, Clippy with warnings denied, the CLI build, both
  Metal source checks, and the fmt and diff checks passed.
  `python3 tools/build.py build` and `python3 tests/run.py --no-build` passed
  165 of 165, including `metal_rmsnorm_silu`.

Linux x86_64 at batch-3 close (Docker `rust:1.98.1-bookworm`, emulated,
repository mounted read-only):
- The warnings-denied `--all-targets` check passed.
- 319 of 320 VM tests passed (335 minus 15 macOS-only Metal tests).
- The failure, `vm::http::tests::http_live_request_and_response_mapping`,
  touches no GPU code; `http.rs` is unchanged in the working tree. Its client
  gives up after 1000 ms, and the test server's read failed under parallel
  load in emulation. Run alone, it passed 3 of 3 times. Treated as an
  emulation timing flake.

Batch 3 is closed (2026-11-21). The gate (numerical/reference agreement,
bounds, residency and cleanup) is met for contiguous F32 resident operations,
F16 tables and F16-to-F32 casts.

Not covered, and deferred until a later gate needs it:
- resident `log` and `logsumexp`;
- reductions and softmax along a non-last axis;
- views as inputs to anything except elementwise operations;
- F32-to-F16 casts, for the F16 KV cache in batch 5.

SPEC names `softmax` among the operations that may differ by f32 rounding
(D038, approved 2026-11-21).

### 4. Quantized matrix multiplication

Consume the exact packed formats selected in batch 2. Decode bounded blocks
while calculating; do not expand the full model into floating-point weights.
Include the required dense and expert-selected layouts.

Gate: independent CPU decoding agrees with GPU output; block boundaries,
scales, malformed metadata and matrix/vector cases pass. Stop.

#### Batch 4 plan (approved 2026-11-21)

Lana had no tensor type that can hold a GPTQ word exactly: f32 keeps 24 bits,
f64 doubles memory and Apple GPUs cannot read it, and f16 rewrites NaN
patterns. The user chose a storage-only `u32` dtype (option A) over an opaque
weight value, and full integer arithmetic stays a separate future decision.
Making a rejected operation succeed later is compatible.

1. Done 2026-11-21: SPEC text for `u32` and `gptq_matmul`, recorded as D039
   (approved).
2. Done 2026-11-21: host `u32`. `TensorDtype::U32` is 4 bytes and reads as an
   exact integer. `tensor(values, dtype: "u32")` rejects a non-integer or a
   value outside `[0, 2^32)` with `InvalidParameters`. One guard,
   `rejects_u32` in `vm/tensors.rs`, returns `Type` from every
   tensor-computing host call that receives a `u32` tensor (searching up to
   four arrays or maps deep) or the string `"u32"`, and binary operators
   reject it too. Without the guard those operations silently compute on the
   integers (`exp` gave 2); mutation-checked. `tests/test_tensor_u32.py` covers
   the supported operations on CPU and Metal plus 16 rejections. 335 VM tests,
   Clippy, fmt and the full suite (166/166) passed. Linux was not rerun: no
   platform-specific code changed.
3. Done 2026-11-21: host `gptq_matmul`, including the stacked-expert form, so
   the compiler and bootstrap change only once. Host ID 223 (BYTECODE.md);
   compiler wiring in `emitter.lana` and `resolver.lana`; the bootstrap
   `compiler.lasm` was regenerated and reaches a byte-identical fixed point.
   The CPU sums exact products in f64 and rounds once to f32.
   `tests/test_gptq_matmul.py` checks 17 error cases (one Metal-only), an
   empty input width, and dense and expert results against an independent
   numpy decode: worst 0.90 of a single-rounding bound. Mutations of the zero
   (8 to 7) and the group index were caught. 335 VM tests and 167/167 suite
   passed. Workspace Clippy fails on an unrelated `let_and_return` in
   `lana-runtime/src/dataset_source_codec.rs` (unchanged from HEAD; new lint in
   Rust 1.100); `lana-vm` and `lana-bytecode` are clean.
4. Done 2026-11-21: Metal `gptq_matmul` (`resident_gptq`), one thread per
   output, decoding nibbles inside an f32 sum in index order; no expanded
   weights. The host uses it when `x`, `qweight` and `scales` are contiguous
   on Metal; other Metal layouts take the host loop. A Rust test confirms
   zero reads, one dispatch, and bit equality with the CPU on exact inputs.
   The numpy test at n = 2048 (16 groups), m = 40: worst 0.0020 of the
   frozen sum bound `(n+1)u * sum|terms|` for three tokens and 0.0011 for one.
   Kernel mutations of the group index and nibble order were caught. 336 VM
   tests and 167/167 suite passed. Not tuned for speed (batch 8).
5. Done 2026-11-21: Metal stacked-expert form. `resident_gptq` takes
   `[tokens, n, m, k, experts]` (k = 0 is dense) and an optional `slots`
   buffer, and checks slots on the GPU with `resident_gather`'s rule: bitwise
   subnormal and non-finite tests, and the first bad slot decides between
   `InvalidParameters` and `Key`. With m = 0 the kernel would run no threads,
   so that case takes the host loop to keep slot errors identical. A Rust test
   checks zero reads, one dispatch, bit equality with the host on exact inputs
   (repeated, unused and `-0` slots), and identical errors for ten bad slot
   sets (fraction, `E`, `-1`, NaN, both infinities, a subnormal, both
   orderings of two bad slots, 2^24 + 1). numpy: Metal experts worst 0.0034
   of the frozen sum bound. Kernel mutations (no subnormal check, wrong expert
   offset, reversed priority) were caught. 337 VM tests and 167/167 suite
   passed.
6. Done 2026-11-21: resident F16-weight matmul. `matmul(x, transpose(w))`
   with f32 `x [T, k]` and a contiguous f16 `w [n, k]` on Metal runs
   `resident_matmul_f16t`; `transpose` already shares the buffer, so nothing
   is copied. Before this, the host path would have built a 2.5 GB f64 copy
   of `lm_head`. Other f16 layouts still take the host path. A Rust test
   checks zero reads, zero uploads, one dispatch, bit equality with the host
   on exact inputs over two partial thread groups, and the same shape error.
   The numpy test adds a router-shaped `[128, 2048]` weight: CPU and Metal
   both 0.0011 of the frozen sum bound. The CPU also sums f16 matmul in f32
   (BLAS sgemm), so the sum bound applies to both. A transposed-indexing
   kernel mutation was caught. 338 VM tests and 167/167 suite passed.
7. Done 2026-11-21: the gate.
   - Real tensor: `tests/gptq_checkpoint_sample.py` (not in `cases.json`; it
     downloads) fetched layer 0 `self_attn.k_proj` from the pinned revision by
     range reads: 552,960 bytes, using the batch-2 cached header. `g_idx` is
     `i / 128`, every `qzeros` word is `0x77777777`, and all scales are finite.
     Against an independent numpy decode on 1,536 outputs: CPU 0.95 of the
     single-rounding bound (correct rounding), Metal 0.0018 of the sum bound.
   - Non-finite scales: a Rust test confirms infinite and NaN scales give the
     same IEEE results on CPU and Metal, and f16 max and subnormal scales stay
     finite and agree.
   - Malformed metadata, block boundaries and matrix/vector cases: covered by
     slices 3 to 6.
   - macOS: 339 VM tests, 28 bytecode tests, 167/167 suite, fmt and diff
     checks. Clippy is clean for `lana-vm` and `lana-bytecode`; the workspace
     run still fails only on the unrelated `lana-runtime` lint.
   - Linux (Docker `rust:1.98.1-bookworm`, emulated x86_64): warnings-denied
     check passed; 320 VM tests and 28 bytecode tests passed. The batch-3 HTTP
     flake did not recur.

Batch 4 is closed. Deferred: kernel speed (one thread per output, batch 8);
f16 weights in layouts other than `transpose` of a contiguous `[n, k]`; fuzz
targets were updated but not compiled (they need nightly).

Non-finite scales are not checked by the operation: they produce IEEE
results as in `matmul`, and the batch-9 loader rejects them.

### 4b. Device interface and continuous GPU oversight (planned 2026-11-21)

Product direction (user): portable (Metal now, CUDA later), pitched as
"maintain oversight over how the model uses your GPU". Today the `gpu`
capability is checked only by `to_device`; resident operations ignore a later
revocation, which already contradicts SPEC's "revocation invalidates later use".

1. Done 2026-11-21: SPEC, VM.md and D040 text (approved).
2. Done 2026-11-21: neutral names and one entry point each for uploads and
   work. Renamed `metal_buffer`/`metal_charge` to `device_buffer`/
   `device_charge`, `TensorStorage::Metal` to `TensorStorage::Device`,
   `promote_metal` to `promote_device` (the only `ResidentBuffer::new` caller)
   and `resident_result` to `device_dispatch` (the only
   `ResidentBuffer::compute` caller). `to_device` now uploads through
   `promote_device`, which charges the copy's exact size; before, it charged
   the source buffer, which is twice the size for an f32 tensor built by
   `tensor(...)`. No other behavior changed: 339 VM tests, 167/167 suite,
   Clippy and fmt passed.
   Found: the legacy `gpu_matmul(a, b, "float32")` built-in copied to the GPU
   through `metal_sgemm` with no capability at all. The user chose to retire
   it (D041): the compiler drops the name (bootstrap regenerated, fixed point),
   host ID 97 stays reserved and returns `LANA_ERR_CAPABILITY`, and
   `tensor_gpu_matmul`, `metal_sgemm` and the Metal `sgemm` copy path are
   deleted (the `sgemm` kernel stays; resident matmul uses it). The completion
   failure test moved to the resident source chain.
   `tests/regression/gpu_matmul_retired.lana` checks the compile failure.
   337 VM tests and 168/168 suite passed.
3. Done 2026-11-21: `Tensor.device_grants` holds the `gpu` capabilities;
   `to_device` records its token, views copy it, and every host-computed device
   result inherits the union of its device operands' grants
   (`inherit_device`). `device_grants` checks them: a revoked grant, or a
   device tensor with none (fail closed), is `LANA_ERR_CAPABILITY`. The check
   runs in `device_dispatch` (all operands), `promote_device` (also for tensors
   that already have a buffer, so `transpose` is covered), the contiguous
   `reshape` view and slicing views. Reads into host values stay allowed:
   `to_cpu`, printing, single elements and whole-tensor reductions to a number.
   The Rust test covers 15 operation families after revocation, a two-token
   product (revoking one stops only work that depends on it), no partial
   result, and the allowed reads; `tests/regression/metal_revoked_capability.lana`
   checks the same from source. Mutations (dispatch skips the check; views skip
   it) were caught. 338 VM tests and 168/168 suite passed.
4. Done 2026-11-21: the gate. SPEC was clarified (approved): operations that
   only read Metal values into host values stay allowed after revocation.
   macOS: 338 VM tests, 28 bytecode tests, 168/168 suite, Clippy for
   `lana-vm` and `lana-bytecode`, fmt and diff checks. Linux (Docker
   `rust:1.98.1-bookworm`, emulated x86_64): warnings-denied check passed;
   319 VM tests (two retired `gpu_matmul` unit tests removed, one
   cross-platform retirement test added) and 28 bytecode tests passed.

Batch 4b is closed. Every GPU upload and dispatch goes through
`promote_device` or `device_dispatch`, which check the retained `gpu`
capabilities; `gpu_matmul` is retired (D041).

No backend trait until a second backend exists. A per-run GPU log was
rejected by the user.

### 5. Attention and cache operations

Support query/key normalization, RoPE, causal grouped-query attention and
bounded cache updates. Model-specific cache policy remains outside the backend.

Gate: whole-sequence and incremental execution agree; masking, position bounds,
reset, overflow and cache lifetime pass. Stop.

#### Batch 5 plan (approved 2026-11-21)

Lana has no `sin`/`cos`, no `concat`, Metal `matmul` is 2-D only, and tensors
are immutable. The user chose (A) an immutable cache that grows by `concat`,
and (B) model-specific limits (Qwen's 40,960 positions, the f16 KV range
before the cast, cache capacity) in the Qwen harness, not in the built-ins.

1. Done 2026-11-21: SPEC, BYTECODE and D042 text (approved).
2. Done 2026-11-21: resident F32-to-F16 cast (`resident_cast_f32_f16`) and
   `concat` (`resident_concat`, copying 16-bit words, so every device dtype
   shares one kernel; views take the host path). Host IDs 224 to 226 and the
   compiler entries for `concat`, `rope` and `attention` landed together; the
   bootstrap was regenerated at a fixed point. `rope` and `attention` return
   `UnsupportedOperation` until slices 4 and 5. A same-dtype `cast` now checks
   D040 capabilities (it returns a view).
   Found and fixed: the host F16 conversion rounded twice in the subnormal
   range (0x34900001 gave 0x0004, not 0x0005). It now rounds once from the
   53-bit significand. Metal and host agree bit for bit on every f16 value,
   every midpoint and one ulp either side, specials and 1,000,000 random f32
   patterns; 13,000 f64 values match numpy `float16` (1,072 differed before).
   Not fixed: the BF16 conversion has the same pattern for bf16 subnormals
   (below 1.2e-38); no device path uses bf16.
   Also found: `tests/cases.json` `contains` entries are regular expressions,
   so bracketed output like `[0, -3]` matched almost anything. The batch-1
   `native_tensor_scalar_operand_order` patterns and the new `tensor_concat`
   patterns are now escaped.
   A concat-kernel mutation was caught. 341 VM tests and 169/169 suite
   passed.
3. Done 2026-11-21: q/k norm needs no new kernel. `reshape` to
   `[T, heads, 128]`, then the RMSNorm composition with a broadcast f16
   weight. `tests/test_metal_rmsnorm_silu.py` now checks q `[3, 32, 128]` and
   k `[3, 4, 128]` against numpy: worst 0.048 and 0.038 of the RMSNorm bound
   with K = 128. A Rust test confirms zero reads and 14 dispatches (seven per
   tensor). 342 VM tests and 169/169 suite passed.
4. Done 2026-11-21: `rope`. The host builds the (cos, sin) table in f64 and
   rounds it once to f32; on Metal the table is uploaded through
   `promote_device` with the operands' capabilities and `resident_rope`
   rotates each pair; otherwise the host rotates in f64 and rounds once.
   `tests/test_rope_attention.py` checks 10 error cases (11 on macOS) and,
   against numpy with exact f64 cos/sin, Qwen's `[5, 32, 128]` at base 1e6 with
   positions up to 40,959 and 2^24 - 1: CPU 0.40, Metal 0.51 of a 4u bound.
   A Rust test confirms one dispatch, no reads back, and only the 96-byte
   table uploaded; the revocation test now covers `rope` and `concat`. A
   rotation-sign kernel mutation was caught. 343 VM tests and 170/170 suite
   passed.
5. Done 2026-11-21: `attention`. The host computes each (query, head) in f64
   in two passes over keys `j <= position`. Metal (`resident_attention_f16`/
   `_f32`, head width <= 256) runs one 256-thread group per (query, head) and
   takes keys in fixed 256-key chunks with an online softmax, so a query's
   result never depends on how many queries share the call. Positions are
   validated on the host from its copy (no reads back).
   - numpy: Qwen's layout (32 query heads, 4 KV heads, width 128) with f16 and
     f32 K/V, a 600-key case across two chunk boundaries, and out-of-order
     positions; worst 0.105 of an error bound built from the frozen sum and
     exp bounds. 11 attention error cases (12 on macOS).
   - Incremental equals whole sequence bit for bit on CPU and on Metal, at
     steps 0, 1, 255, 256 and 299 of 300; one dispatch, zero reads.
   - Kernel mutations (mask excludes the own position, wrong KV head, no chunk
     rescale) were caught.
   - 344 VM tests and 170/170 suite passed.
6. Done 2026-11-21: KV cache composed in Lana source
   (`tests/test_kv_cache.py`). Harness functions hold Qwen's policy:
   `kv_check` returns `"limit"` when the cache would exceed its capacity and
   `"overflow"` when a value is outside the f16 range, before the cast;
   `kv_append` asserts the check and joins with `concat`. (Lana does not type
   a function's return as a Result, so the harness uses status strings.) On
   CPU and Metal: six one-token steps at Qwen's layout equal one
   whole-sequence call bit for bit; a full cache reports `limit` and is
   unchanged; a reset cache replays step 1 exactly; `70000` reports
   `overflow`; an infinite value fails in the range check's reduction with
   `LANA_ERR_INVALID_PARAMETERS`, so nothing is cached. Whole-sequence rows
   match numpy. A Rust test grows a Metal cache 64 times: live memory tracks
   only the current cache and returns to baseline. 345 VM tests and 171/171
   suite passed.
7. Done 2026-11-21: the gate. Mutations were run per slice (concat kernel,
   rope sign, attention mask/KV head/chunk rescale), all caught. macOS: 345
   VM tests, 28 bytecode tests, 171/171 suite, Clippy for `lana-vm` and
   `lana-bytecode`, fmt and diff checks. Linux (Docker
   `rust:1.98.1-bookworm`, emulated x86_64): warnings-denied check passed;
   320 VM tests and 28 bytecode tests passed. The batch-2 RoPE, attention and
   KV-cache contract rows were revised for D042.

Batch 5 is closed. Deferred: the bf16 subnormal double rounding (no device
path uses bf16); attention speed (one group per query and head, batch 8);
head widths above 256 take the host path.

All new device work goes through `promote_device`, `device_dispatch` and
`inherit_device` (D040).

### 6. MoE primitives

Support routing softmax, top-k, selected-weight renormalization, expert selection
and weighted accumulation. Define tie and accumulation behavior. Retain the
model's full expert set and top-8 routing.

Gate: reference agreement for repeated selections, unused experts, ties,
multiple tokens and invalid indices. Stop.

Slices (planned 2026-11-22):

1. Done 2026-11-22: SPEC `topk` and the per-slot `gptq_matmul` input, BYTECODE
   host ID 227, D043, Router row revised. `norm_topk_prob: true` confirmed in
   the pinned GPTQ config.
2. Done 2026-11-22: host `topk` (host ID 227) through compiler, bytecode,
   verifier, fuzz list and object effects; bootstrap regenerated byte-stable.
   `tests/test_topk.py`: error contract, NaN anywhere rejects, `+0 == -0` keeps
   the lower position, ties, k = 0 and k = width, rank 3, Metal input returns
   Metal tensors (host-computed, uploaded through `promote_device`), revoked
   `gpu` fails. Mutations (reversed tie order, `total_cmp`) caught. 345 VM
   tests, 28 bytecode tests, 172/172 suite, Clippy, fmt and diff checks.
3. Done 2026-11-22: Metal `resident_topk`, one thread per row, comparing
   order-preserving integer keys of the f32 bits, so subnormals are never
   flushed and `-0` keys as `+0`. Two dispatches (values, then indices) through
   `device_dispatch`; a NaN sets status 1 (`InvalidParameters`). Rust test: 3
   rows of subnormals, signed zeros, infinities and ties equal the host bit for
   bit, with 2 dispatches and 0 reads; NaN fails on both devices. Mutations
   (no `-0` normalization, raw-bit keys, `>=` tie step, no NaN check) caught by
   both tests after the Rust rows were permuted per row and the Python signed
   and NaN cases were run on Metal. 346 VM tests, 28 bytecode tests, 172/172
   suite, Clippy, fmt and diff checks.
4. Done 2026-11-22: per-slot `[T, k, n]` input for `gptq_matmul` on host and
   Metal (`Op::Gptq` params gain `per_slot`). Fixed a pre-existing Metal
   mismatch: slots `[T, 0]` were rejected on Metal while the host returned an
   empty result; k = 0 now takes the host path. `tests/test_gptq_matmul.py`:
   six new error cases, k = 0 on both devices, per-slot against numpy (CPU 0.89,
   Metal 0.0033 of the bound). Mutations (kernel and host ignore the per-slot
   row) caught. 346 VM tests, 28 bytecode tests, 172/172 suite, Clippy, fmt and
   diff checks.
5. Done 2026-11-22: `tests/test_moe.py`, a Qwen-style MoE block in Lana source:
   harness functions `route` (`topk(logits, 8)` then `softmax`), `silu_mul`
   and `combine` (`sum(y * w, 1)`), with `gptq_matmul` slots for gate/up and
   the per-slot form for down. 128 experts, T 4, hidden 256, expert width 128.
   Each stage is checked against numpy f64 from Lana's previous-stage output
   (worst Metal ratio: logits 0.0086, weights 0.17, gate 0.012, up 0.010,
   silu*up 0.35, down 0.036, combine 0.12; CPU no worse). Planted cases: router
   rows 5 and 9 tie exactly and are selected in index order; a repeated token
   repeats its selection and output; 23 of 128 experts used; f64 logits select
   the same experts; CPU and Metal select the same experts. Flat JSON keeps
   parsing inside the default 256 MiB (nested lists ran out of memory).
   Harness mutations (no softmax, SiLU sign, combine axis) caught. 173/173
   suite. Found: `sum` over axis 1 and batched matmul are not resident, so the
   combine runs on the host for T > 1 (batch 7: reshape for T = 1, or a kernel).
6. Done 2026-11-22: the gate. Repeated selections, ties and multiple tokens
   from slice 5. Unused experts: infinite scales in all 105 unused experts leave
   every stage bit-identical on CPU and Metal (poisoning one used expert fails
   the run). Invalid slots: the Rust Metal slot test now covers the per-slot
   input too (bit-identical output; first bad slot decides `Key` vs
   `InvalidParameters` on both devices). Mutations were run per slice, all
   caught. macOS: 346 VM tests, 28 bytecode tests, 173/173 suite, Clippy for
   `lana-vm` and `lana-bytecode`, fmt and diff checks. Linux (Docker
   `rust:1.98.1-bookworm`, emulated x86_64): warnings-denied check passed; 320
   VM tests and 28 bytecode tests passed.

Batch 6 is closed. Deferred: the combine (`sum` over axis 1) runs on the host
for T > 1; `topk` is one thread per row (fine for 128, slow for a vocabulary);
SiLU via `exp(0 - g)` fails if a gate value is below about -88, where SiLU is
0 (check real gate ranges in batch 9).

### 7. Complete synthetic Qwen-shaped layer

Compose attention, residuals, normalization and MoE in a test harness using
Lana's canonical runtime. Begin with small deterministic tensors; then exercise
actual model dimensions within a stated resource cap.

Gate: intermediate and final reference agreement, resident execution and bounded
memory. Resolve the first divergence before proceeding. Stop.

Slices (planned 2026-11-22; the user chose A, B and C1):

1. Done 2026-11-22: SPEC `read_tensor` and `--stats` device totals, BYTECODE
   host ID 228, D044.
2. Done 2026-11-22: resident sum, mean, max and min over any axis.
   `resident_reduce` takes an `inner` stride and reduces the middle axis of
   `[outer, k, inner]`; softmax stays last-axis only. Rust test: every axis of
   [3, 5, 7], [2, 8, 300] and [1, 300, 2], positive and negative axes, one
   dispatch and no reads each; max/min bit-identical, sums within the frozen
   bound; a non-finite middle-axis value fails on both devices. Mutations
   (element stride, sum stride, base offset) caught. The MoE combine now runs
   on Metal (worst 0.20 of its bound). 347 VM tests, 28 bytecode tests,
   173/173 suite, Clippy, fmt and diff checks.
3. Done 2026-11-22: `read_tensor` (host ID 228) through compiler (effect `io`,
   like `read_text`), bytecode, verifier, fuzz list and object effects;
   bootstrap regenerated byte-stable. `tests/test_read_tensor.py`: f32, f16 and
   u32 at unaligned offsets, scalar and empty shapes, 17 error cases, the memory
   limit applies before reading. Rust test: NaN payload, -0, subnormal and
   infinity keep their bits. Mutations (offset ignored, length off by one)
   caught. 348 VM tests, 28 bytecode tests, 174/174 suite, Clippy, fmt, diff.
4. Done 2026-11-22: `metal::totals` (process-wide atomics) counted at the
   three choke points: kernel completion, `promote_device`, and
   `tensor_get_real` on device storage. `lana run --stats` reports them under
   `device`. `tests/test_device_stats.py`: exact counts for a small program
   (2 dispatches, 1 upload of 24 bytes, 10 reads, 0 for reading an uploaded
   tensor), zeros without a device, identical output with and without
   `--stats`. 348 VM tests, 175/175 suite; Clippy for `lana-vm`,
   `lana-bytecode` and `lana-cli` (no-deps; the known `lana-runtime`
   `let_and_return` lint is unchanged from HEAD).
5. Done 2026-11-22: `tests/qwen/qwen_layer.lana` (reusable harness:
   `rms_norm`, `kv_check`/`kv_append`, `qwen_attention`, `qwen_moe`,
   `qwen_layer`, each recording intermediates in a trace map) and
   `tests/test_qwen_layer.py`: H 256, 4/2 heads of 64, 128 experts x 128, top 8,
   weights from one raw file through `read_tensor`. Prefill (5), three
   one-token decode steps, and the whole sequence (8), every one of 23 stages
   against numpy f64 from Lana's previous stage, on CPU and Metal (worst Metal
   ratio 0.45, at k rope). Metal cached decoding equals the whole sequence bit
   for bit; on the CPU the first stage that differs is the router logits (BLAS
   blocking depends on the token count), within 1e-5 relative at the output.
   Residency (`--stats`): reads are exactly 16 range-check values plus the
   printed outputs; 12,416 bytes uploaded beyond 6,656,256 bytes of weights
   (inputs, positions, rope tables, scalar operands). Also made whole-tensor
   `max`/`min` resident (one dispatch, one read; host after revocation) so the
   KV range check no longer reads rows back. Mutations (q_norm weight,
   residual, cache order, missing k rope) caught. 348 VM tests, 176/176 suite.
6. Done 2026-11-22: `python3 tests/test_qwen_layer.py <cli> full` (opt-in, not
   in cases.json): one layer at real sizes (hidden 2048, 32/4 heads of 128, 128
   experts of 768, top 8), 321,692,160 bytes of synthetic weights in a temp file
   (deleted after), prefill 4 plus 2 decode steps plus the whole sequence, under
   `--memory-limit-mib 1024`. Every stage agrees with numpy f64 on CPU and Metal
   (worst Metal ratio 0.48, at k rope; combine 0.26). Metal cached decoding
   equals the whole sequence bit for bit; CPU first differs at the router
   logits. Residency: reads are exactly 12 range-check values plus the printed
   output; 55,392 bytes uploaded beyond the weights. Peak resident set 758 MiB
   (weights 307 MiB: a CPU copy and a device copy, plus parsing and scratch).
   `--memory-limit-mib 512` fails cleanly with `LANA_ERR_OOM`. Whole test 5 s.
7. Done 2026-11-22: the gate. Intermediate and final agreement at small and
   real sizes on CPU and Metal (slices 5-6); resident execution shown by
   `--stats` (reads are only the KV range-check values and printed outputs);
   bounded memory (758 MiB peak under a 1 GiB cap; 512 MiB fails cleanly).
   Mutations were run per slice, all caught. macOS: 348 VM tests, 28 bytecode
   tests, 176/176 suite, Clippy for `lana-vm`, `lana-bytecode` and `lana-cli`
   (no-deps), fmt and diff checks. Linux (Docker `rust:1.98.1-bookworm`,
   emulated x86_64): warnings-denied check of `lana-vm`, `lana-bytecode` and
   `lana-cli` passed; 321 VM tests and 28 bytecode tests passed.

Batch 7 is closed. Deferred: uploads keep a CPU copy, so weights cost about
twice their size (batch 8: drop the host copy after upload); one 256-thread
group per reduction output, and the scalar GPTQ and topk kernels (speed, batch
8); the CPU's f16 router matmul depends on the token count through BLAS
blocking, so CPU cached decoding is within rounding, not bit-identical; SiLU via
`exp(0 - g)` still fails below about -88 (check real gate ranges in batch 9).

### 8. Capacity and reuse

Test representative storage sizes, cache growth and repeated layer execution.
Set an explicit safe cap using available memory and device limits. Account for
weights, scratch, staging, cache and retained capacity.

Gate: stable repeated memory use, clean failures and a concrete full-model
memory/disk budget. Stop.

Slices (planned 2026-11-22; the user chose A, B and C):

1. Done 2026-11-22: SPEC (`to_device` keeps no CPU copy; the recommended
   working-set cap; reads of uploaded tensors count) and D045.
2. Done 2026-11-22: `promote_device` replaces a tensor's CPU storage with the
   device buffer, and `to_device` uploads a whole contiguous CPU tensor from
   its own storage (no extra copy; the source keeps its storage). Rust test
   `upload_keeps_no_cpu_copy`: live bytes unchanged across a 4 MiB upload; a
   sharing source keeps its storage until dropped. Reads of uploaded tensors
   now count (rope and attention read each position once; test expectations
   updated). Full-size layer peak resident set fell from 758 MiB to 452 MiB
   (weights 307 MiB); its clean-failure check moved to 256 MiB, since 512 MiB
   now fits. 349 VM tests, 176/176 suite.
3. Done 2026-11-22: measured on this M4 Pro (48 GiB): recommended working set
   40,200,896,512 bytes (37.4 GiB), largest buffer 30,150,672,384 bytes
   (28.1 GiB). `metal::fits` refuses an allocation larger than the largest
   buffer or past the room left in the working set (working set minus
   `currentAllocatedSize`); `promote_device` and `device_dispatch` check it
   after reserving the VM charge and return `LANA_ERR_OOM`. Rust test (a
   test-only `ROOM` override, independent of other threads): a 4 MiB upload and
   a 4 MiB kernel output are refused with no partial result, a small output
   still fits, and the upload succeeds without the override. Mutations (either
   check removed) caught. 350 VM tests.
4. Done 2026-11-22. Found and fixed a Metal leak: each dispatch created an
   autoreleased command buffer and encoder, and recompiled the whole shader
   library, with no autorelease pool in the CLI. The process grew about 70 KB
   per dispatch (562 MiB at 128 small decode steps, 1,081 MiB at 256) until
   Metal object creation failed after about 16,000 dispatches, reported as
   `LANA_ERR_UNSUPPORTED_OPERATION`. Now each dispatch drains its own pool, and
   the library is compiled once with one cached pipeline per kernel (the queue
   stays per dispatch for the driver-failure probes). After: 43 MiB at 128
   steps, 70 MiB at 2,048 steps (120,891 dispatches), flat from 1,024.
   `tests/test_qwen_layer.py` repeat checks (`repeat_program`, a Lana loop
   with one trace map): dispatches, reads and uploads grow exactly linearly
   (8/16/64 steps); 512 CPU steps fit in the smallest cap that fits 128
   (10 MiB), and 128 Metal steps in the cap that fits 32 (10 MiB); Metal peak
   resident set +2.4 MiB from 32 to 128 steps (without the pool: +119 MiB,
   caught). Observed: a discarded map holding tensors is reclaimed only under
   memory pressure, so end-of-run live bytes overstate use; the cap search is
   the leak measure. Also observed: about 2-3 ms per dispatch, mostly system
   time (speed, deferred). 350 VM tests, 176/176 suite (136 s).
5. Done 2026-11-22: `tests/test_qwen_layer.py <cli> full` now also runs one
   real layer's weights 48 times, each pass with its own KV cache, through
   prefill 4 and 2 decode steps on Metal: 17.5 s, 8,496 dispatches (2,832 per
   pass, about 5.8 s per pass), peak resident set 446 MiB, finite output. It
   fits in 413 MiB and not in 408 MiB: 307 MiB of weights, plus about 96 MiB
   for the largest tensor (a stacked expert projection), which exists twice
   while it uploads (CPU read, then device copy), plus about 10 MiB of scratch,
   inputs, program and KV.

   **Full-model budget (Qwen3-30B-A3B GPTQ-Int4 on this harness).**

   | Part | Bytes | Basis |
   |---|---|---|
   | Layer weights | 48 x 321,692,160 = 15,441,223,680 | measured per layer (GPTQ q/s, norms, router) |
   | Embedding + `lm_head` (f16) | 2 x 622,329,856 | 151,936 x 2,048 x 2 |
   | Final norm | 4,096 | |
   | **All weights** | **16,685,887,488 (15.54 GiB)** | |
   | Upload transient | 622,329,856 (593.5 MiB) | largest tensor, briefly held twice |
   | KV cache | 98,304 per token: 384 MiB at 4,096; 3.75 GiB at 40,960 | 48 x 2 x 4 x 128 x 2 |
   | Scratch, inputs, program | about 10 MiB | measured at depth 48 |
   | Process overhead beyond the VM limit | about 33 MiB | peak resident set minus the VM cap |

   - VM cap: `--memory-limit-mib 17408` (17 GiB) for a 4,096-token context
     (need 16.50 GiB); about 20.5 GiB for the full 40,960 positions.
   - Device: this Mac's recommended working set is 37.4 GiB and largest buffer
     28.1 GiB, so it fits. The D045 cap refuses a Mac whose working set is
     under about 17 GiB with `LANA_ERR_OOM`. Working sets of other Macs were not
     measured; a 24 GB Mac is likely below, 32 GB likely above.
   - Disk: the checkpoint is one 16,933,256,392-byte file (15.77 GiB);
     `read_tensor` reads it in place, so no copy is needed for dense tensors.
     Open for batch 9: experts are separate tensors in the checkpoint, but the
     kernel takes a stacked `[128, ...]` buffer. Stacking with `concat` copies
     quadratically; the options are a one-time stacked file (about 14.5 GB more
     disk) or a loader that reads many ranges into one tensor.
   - Time: about 5.8 s per decode token (2,832 dispatches at about 2 ms each,
     mostly system time). Speed is not a gate here.
   - Retained capacity: none; device buffers are freed when their tensors are
     dropped, and peak resident set stays flat over repeated steps (slice 4).
6. Done 2026-11-22: the gate. Stable repeated memory (slice 4: flat caps and
   flat peak resident set, the Metal leak fixed); clean failures (working-set
   cap and memory limit give `LANA_ERR_OOM`; 256 MiB below one layer fails
   cleanly); a concrete full-model memory and disk budget (slice 5). Mutations
   per slice, all caught. macOS: 350 VM tests, 28 bytecode tests, 176/176 suite,
   Clippy for `lana-vm` and `lana-bytecode`, fmt and diff checks. Linux (Docker
   `rust:1.98.1-bookworm`, emulated x86_64): warnings-denied check of
   `lana-vm`, `lana-bytecode` and `lana-cli` passed; 321 VM tests and 28
   bytecode tests passed.

Batch 8 is closed. Deferred: speed (about 2 ms per dispatch, mostly system
time; a queue and an output buffer per dispatch, and a synchronous wait); the
upload transient (read straight into a device buffer to avoid holding the
largest tensor twice); stacking separate checkpoint experts (batch 9).

### 9. Real checkpoint layer

Use a narrow loader outside the backend. Pin revision and validate names,
shapes, layouts, dtypes and file ranges. Obtain independent reference outputs
using identical quantized weights. Download only what is needed where possible.

Gate: intermediate and final agreement, with quantization differences separated
from backend errors. Report resource use. Stop.

Slices (planned 2026-11-22; the user chose A, B and C):

- A: the loader writes the separate expert tensors stacked into its own layer
  file (about 310 MB for one layer). Revisit at batch 10, where the full model
  would need about 14.5 GB more disk; the alternative is a built-in that reads
  many file ranges into one tensor.
- B: layer 0 only, by HTTP range reads from the pinned GPTQ revision
  `9b534e4318b7ebc3c961a839f13eb18b1833f441` (about 330 MB: the 9,080,000-byte
  header, all layer-0 tensors including `qzeros`/`g_idx`, a few embedding
  rows). Cached outside the repo in `~/.cache/lana-gpu/`.
- C: BF16 comparison weights only for what the run uses (attention plus the
  routed experts, about 100 MB) from `Qwen/Qwen3-30B-A3B` at
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`. Informational, never pass/fail.

1. Done 2026-11-22: this plan. No SPEC change: the loader is test code outside
   the backend, and the layer reads its file through `read_tensor` (D044).
2. Done 2026-11-22: `tests/qwen/checkpoint.py`. It validates the whole header
   (8-byte length 9,080,000; 74,739 tensors; every dtype, size and byte range
   inside the 16,924,176,384-byte payload; no overlaps; no trailing bytes), the
   header metadata and `config.json` (4 bits, group 128, `sym`, no `desc_act`),
   then layer 0 against the batch-2 table (exactly 1,557 names, dtypes and
   shapes). Every quantized tensor is checked, not samples: `g_idx = i / 128`,
   `qzeros` all `0x77777777`, all F16 values finite. Layer 0 is two contiguous
   runs, so two range reads (316,391,424 bytes of I32 words, 10,265,088 of
   F16); cached in `~/.cache/lana-gpu/` (323 MB). `curl --max-filesize` refuses
   a server that ignores the range (floor 1 MiB: the cap also applies to the
   redirect body). `harness_weights` stacks the experts to `[128, ...]`; the
   test writes them into its temporary layer file for `read_tensor` (choice A).
   Mutations (wrong shape, wrong dtype, overlap, past payload, missing tensor,
   wrong table shape, a `qzeros` bit, a `g_idx` bit, an inf scale): 9 of 9
   caught.
3. Done 2026-11-22: `embedding_rows` reads one 4,096-byte row per token (24 KB).
   Fixed token IDs `[9707, 11, 1879, 0, 576, 3974]`, arbitrary rather than a
   tokenized text. Row RMS 0.012 to 0.022, largest magnitude 0.303; one row
   matched an independent range read.
4. Done 2026-11-22: `tests/test_qwen_layer.py <cli> real` runs layer 0 through
   the unchanged harness on CPU and Metal (prefill 4, 2 decode steps, then the
   whole sequence), every stage against numpy f64 on the same GPTQ weights,
   reusing the existing reference (a mode of the existing test rather than a
   separate module: same checks, less code). All 23 stages within bound. Worst
   share of the bound, CPU / Metal: rope 0.42 / 0.51, silu*up 0.37 / 0.40,
   attention 0.10 / 0.29, combine 0.15 / 0.23, routing weights 0.06 / 0.22;
   projections at most 0.015. Metal cached decoding equals the whole sequence
   bit for bit; on CPU the first difference is again the router logits (BLAS).
   Gate values lie in [-2.398, 2.231], so the SiLU `exp(0 - g)` overflow below
   about -88.7 does not occur in layer 0 for these tokens (other layers not
   measured). Resources on Metal: 177 dispatches, 50 uploads, 321,747,552
   upload bytes (55,392 beyond the weights), 12,318 reads (the KV range checks,
   positions and printed outputs, as in batch 7), peak resident set 442 MiB
   under `--memory-limit-mib 1024`; about 8 s for the whole test. Mutations in
   the file Lana reads only: a `q_proj` byte, a router byte and a `down` byte
   in every expert are caught at the first affected stage; a `down` byte in
   expert 0 alone passes, because no token routes to expert 0 (unused experts
   are not read).
5. Done 2026-11-22, informational: the same layer in f64 from the same inputs
   with the GPTQ weights and with the BF16 original (attention for all tokens,
   the MoE for the last token, f16 KV policy in both). Last-token layer update
   (output minus input): Lana differs from f64 on the same GPTQ weights by
   3.9e-7 (CPU) and 1.1e-6 (Metal) relative L2, routing identical; GPTQ differs
   from BF16 by 0.062, with 8 of 8 routed experts shared. Weight-level relative
   L2 is 0.30 to 0.34 for q/k/v and 0.19 for the shared experts, about twice a
   plain round-to-nearest of the BF16 weights (0.15 to 0.17), while the
   projection outputs differ less than round-to-nearest's (q 0.026 vs 0.042,
   k 0.032 vs 0.050, v 0.067 vs 0.096): GPTQ trades weight error for output
   error, as designed. BF16 bytes fetched: 115,609,678 (index, 1 shard header,
   attention, norms, router, 8 experts).
6. Done 2026-11-22: the gate. Intermediate and final agreement: all 23 stages
   of the real layer 0 within bound on CPU and Metal (slice 4), and the
   last-token update within 1.1e-6 of f64 on identical quantized weights.
   Quantization difference reported separately: 0.062 against BF16 (slice 5).
   Resources reported (slice 4). No Rust, SPEC or compiler change. macOS: 350
   VM tests, 28 bytecode tests, 176/176 suite (154 s; small mode unchanged),
   fmt and diff checks. Linux (Docker `rust:1.98.1-bookworm`, emulated x86_64):
   warnings-denied check of `lana-vm`, `lana-bytecode` and `lana-cli`; 321 VM
   and 28 bytecode tests. The `real` mode needs the network and is not in
   `tests/cases.json` (like `tests/gptq_checkpoint_sample.py`); the `full` mode
   was not rerun (its branch is unchanged apart from excluding `real`).

Batch 9 is closed. Open for batch 10: the stacked file costs about 14.5 GB
more disk for all 48 layers (or a many-range read built-in); gate ranges of
the other 47 layers are unmeasured; the upload transient and speed remain
deferred from batch 8.

### 10. Full-model execution acceptance

Use the thin model harness, batch size one, fixed token IDs, a short prompt and
a small fixed decode count. Confirm a concrete download and memory plan first.
Tokenizer-driven text generation follows numerical acceptance.

Gate: reference logits within fixed tolerances, cached/uncached agreement,
correct stopping and bounded resource use. Matching token IDs alone is not
sufficient evidence. Stop and report remaining limits.

Slices (planned 2026-11-22; the user chose A, B, C and D):

- A: convert while downloading. Each layer is range-read, validated as in
  batch 9, written as one stacked layer file plus index, and its raw ranges are
  deleted. About 15.6 GB on disk in `~/.cache/lana-gpu/` (75 GiB free).
- B: prompt "The capital of France is", token IDs looked up word by word in the
  pinned `tokenizer.json` (a vocabulary lookup, not a tokenizer). Greedy decode
  of 4 tokens; stop early on 151643 or 151645. " Paris" is a sanity check only.
- C: tolerances, fixed before the run: every layer within the batch-9 bounds
  from Lana's own input; final logits within 1e-3 relative L2 of numpy f64 on
  the identical GPTQ weights, with the same top token at every position. If
  routing flips on a near-tie between Lana and f64, report it and rely on the
  per-layer check. Metal cached decoding equals the whole-sequence run bit for
  bit.
- D: Metal only for the full model; the CPU path was checked per layer in
  batch 9.

1. Done 2026-11-22: this plan. No SPEC change expected: embedding by `gather`,
   `lm_head` by the f16 `matmul`, the next token by `topk(logits, 1)`.
2. Done 2026-11-22: `python3 tests/qwen/checkpoint.py` converts every layer
   (download, the batch-9 validation of every tensor, a stacked file, read back
   bit for bit, then the raw ranges deleted) and the embedding, `lm_head` and
   final norm (each validated: dtype, shape, finite). An index renamed into
   place after the read-back marks a finished file, so the conversion resumes.
   Result: 16,685,925,145 bytes in `~/.cache/lana-gpu/stacked` (the batch-8
   weight budget of 16,685,887,488 plus 49 index files); 20.5 MB of raw cache
   left (header, config, tokenizer, embedding rows). About 8 minutes.
   `harness_weights` now reads a converted layer in place, so batch 9's `real`
   mode no longer downloads.
3. Done 2026-11-22: `tests/qwen/qwen_model.lana`: `qwen_stack` (embedding by
   `gather`, every layer, caches updated in place, optional per-layer trace),
   `qwen_logits` (final norm, f16 `lm_head`), `qwen_generate` (greedy by
   `topk(logits, 1)`, one index read per token; stops after `max_new` or on a
   stop token, which is kept) and `qwen_whole`. The f64 reference moved into
   `tests/qwen/reference.py` (`Layer.check`, `Layer.forward`), shared with
   `tests/test_qwen_layer.py`, whose small and real results are unchanged.
   `tests/test_qwen_model.py` (registered as `qwen_model_small`): two synthetic
   layers, vocabulary 512, `lm_head` a permutation of the embedding so decoding
   walks distinct tokens. CPU and Metal: every stage of both layers within
   bound, final norm and `lm_head` 0.006 of the bound, end-to-end logits within
   2.5e-6 of f64, same top tokens, cached equal to whole (bit for bit on
   Metal), and a stop token ends decoding at the third token. Mutations
   (decode position off by one, stop check removed, `max_new` off by one, no
   final norm, second-best token, cache not kept): 6 of 6 caught. Prompt ids
   from the pinned `tokenizer.json` (11.4 MB): "The capital of France is" is
   `[785, 6722, 315, 9625, 374]`; " Paris" is 12095; the stop ids are checked
   as `<|endoftext|>` and `<|im_end|>`.
4. Done 2026-11-22: `tests/test_qwen_model.py <cli> real`, all 48 layers on
   Metal under `--memory-limit-mib 17408`. Prompt "The capital of France is"
   generates `[12095, 13, 576, 6722]`, " Paris. The capital" (sanity only).
   The whole-sequence call (prompt plus the first three generated tokens, 8
   positions) prints every layer's trace; every stage of every layer is within
   its bound from Lana's own values. Worst share of the bound over all 48
   layers: rope 0.62, silu*up 0.50, routing weights 0.49, attention 0.44,
   combine 0.27; projections at most 0.05. Final norm and `lm_head` 0.003 of
   their bound. Gate values over all layers lie in [-15.53, 52.99]: the SiLU
   `exp(0 - g)` overflow below about -88.7 does not occur for this prompt, and
   no KV row left the f16 range.
5. Done 2026-11-22. Greedy choice and stopping match the printed logits (4
   tokens, no stop token). Cached decoding equals the whole-sequence logits bit
   for bit. Against numpy f64 on the identical quantized weights: following
   Lana's expert selections, the logits agree within 8.6e-5 relative L2 (the
   1e-3 tolerance holds) with the same top token at every position; with f64
   choosing its own experts, 18 of 384 selections flip (first at layer 5; f64's
   k-th minus next router logit at most 0.065 there), the logits differ by up
   to 4.4e-2 relative L2, and the top token is still the same at every
   position. Per plan C, the flips are reported and the per-layer checks carry
   the result. Added beyond the plan: the Lana-routed f64 comparison (asserted
   at 1e-3), routing margins, and a clean `LANA_ERR_OOM` at
   `--memory-limit-mib 15872`, just below the 15,913 MiB of weights.
6. Done 2026-11-22: the gate. Resources for the real run (load, prefill, three
   decode steps, the traced whole sequence): 44.9 s; 14,316 dispatches; 3,044
   uploads of 16,686,679,848 bytes (weights 16,685,887,488); 26,833,092 reads,
   almost all the printed per-layer traces; peak resident set 7.0 to 9.1 GiB
   across two runs, below the weights, so on this Mac it does not capture all
   device memory; the VM cap is the enforced bound. macOS: 350 VM tests, 28
   bytecode tests, 177/177 suite (146 s, with `qwen_model_small`), fmt and diff
   checks; batch 9's `real` mode unchanged. Linux (Docker
   `rust:1.98.1-bookworm`, emulated x86_64): warnings-denied check of
   `lana-vm`, `lana-bytecode` and `lana-cli`; 321 VM and 28 bytecode tests.
   No Rust, SPEC or compiler change in this batch.

Batch 10 is closed: the Metal backend runs the full Qwen3-30B-A3B GPTQ-Int4
model through Lana's runtime, checked against an f64 reference on identical
weights. Remaining limits: one prompt, 4 decode tokens and a 16-position cache
were tested; the reference is numpy code by the same author, not an outside
implementation; no tokenizer (the prompt ids are a vocabulary lookup); speed
(about 2 ms per dispatch) and the upload transient remain deferred from batch
8; the checkpoint is converted into a second 15.6 GB stacked copy rather than
read in place; the CPU path at full depth was not run; Vulkan, CUDA and HIP
backends are later work.

Risks named at planning: the reference is numpy code from the same author, not
an outside implementation (installing torch was ruled out); a deeper layer may
trip the KV f16 range check or the SiLU overflow below about -88, which fails
cleanly and comes back as a decision.

### 11. One submission per token and fewer, faster kernels (planned 2026-11-25)

Goal: resident decode of the pinned model at 80 tokens/s or more on the M4 Pro
(MLX-LM on the same Mac: 90.3 tokens/s, from Accelana's README). Baseline: 5.8 s
per decode token, 2,832 dispatches per token at about 2 ms each, a wait after
every dispatch. User decisions: capabilities are checked when an operation is
requested, and device data errors are reported at the next host read.

1. Done 2026-11-25 (approved): SPEC, VM.md, BYTECODE and D046 text.
2. Done 2026-11-25: batch structure in `metal.rs`, behavior unchanged. One
   command queue per thread, created on first use and retried after a failed
   creation (it used to be created on every dispatch). An open batch holds one
   command buffer, one compute encoder and a 4,096-slot status buffer; each
   dispatch binds its own slot by offset, so no kernel changed. `compute` still
   flushes after every dispatch (a `shortcut:` comment marks it); unit 3 moves
   the flush to host reads and adds charges held until completion and the
   fixed flush size. Test change: `resident_driver_creation_failure_is_recoverable`
   now checks queue failure and retry on a fresh thread, then command-buffer and
   encoder failure. Checks: 350 VM tests (parallel and `--test-threads=1`),
   Clippy with warnings denied, fmt, `git diff --check`, macOS suite 177/177.
3. Done 2026-11-25: dispatches queue. Each batch is a `Fence` (`metal.rs`)
   shared by the buffers it produces; a buffer lists the (fence, slot) pairs it
   depends on, its own first, so a failure reaches later batches that read it.
   Reading bytes waits (`ResidentBuffer::bytes`) and records the failure; the VM
   (`execute_settled`) fails the reading instruction. `to_cpu` and reductions to
   a number return the error directly. Instructions with an outside effect
   (`object_effects::outside_effect`: print, I/O, tasks, external calls,
   persistent stores; not map, index or array writes) first submit the open
   batch and report a failure no read has reported (SPEC sentence added,
   approved 2026-11-25). Queued work holds its inputs' and output's charges until
   its batch completes; batches submit at 4,096 dispatches. Found and fixed:
   `t.data.len()` read the bytes and so waited, which flushed every dispatch;
   `TensorStorage::len` now reads the length only. Found and fixed: a failure
   already reported by `to_cpu` stayed pending and failed the next run; an
   explicit read now clears it, and `Vm::run` starts settled. Test changes:
   tensor-level error tests read through `settled` (the first-read error);
   heap-baseline tests flush first; the chain counters are now 7 allocations
   (one shared status buffer) and one completion. New tests:
   `queued_work_completes_after_revocation`,
   `queued_failure_reaches_every_dependent_read`,
   `full_batch_submits_before_the_next_dispatch`. Cost: queued KV-cache appends
   hold the old caches until the batch completes, up to about twice the cache
   in flight. Checks: 353 VM tests (parallel and serial), Clippy, fmt,
   `git diff --check`, macOS suite 177/177, and `tests/test_qwen_model.py real`
   (QWEN_MODEL_PASS): same tokens, logits within 8.56e-05 of f64 on Lana's
   routing, OOM below the weights; the traced run took 14.4 s against 44.9 s
   in batch 10, with the same 14,316 dispatches. The trace and the harness's
   `kv_check` still read mid-token; decode speed is measured in unit 7.
4. Done 2026-11-25: the harness reads device values once per token. Each KV
   append records its rows' largest square per token as a device tensor
   (|v| > 65504 exactly when v * v > 4290774016, exact in f32); `kv_settle`
   checks them after the token's id read, before the token is used. A direct
   `qwen_layer` call without `trace["ranges"]` checks immediately. `assert` no
   longer counts as an outside effect (its failure carries only its message).
   `--stats` gained `waits` (SPEC, approved with this batch): times the CPU
   waited for unfinished device work. New `tests/qwen/bench_decode.py`
   (unit 7's timing mode, not in cases.json).
5. Done 2026-11-25: `rms_norm` (host ID 229) and `silu_mul` (230): host and
   Metal, compiler wiring, verifier, fuzz list, object effects, bootstrap
   regenerated (fixed point after one generation). Non-finite values give IEEE
   results (SPEC). `tests/test_metal_rmsnorm_silu.py` checks both built-ins on
   Metal and CPU against numpy f64 within the frozen batch 3 bounds (Metal
   rms_norm 2.88e-03, silu_mul 0.383 of the bound); Rust test
   `rms_norm_and_silu_mul_errors_match_and_stay_resident`.
6. Done 2026-11-25, profile-guided. Per-kernel GPU time was measured by
   submitting each dispatch alone (a temporary patch, not committed):
   - `topk` was 48% of GPU time: the 151,936-wide logits row ran on one
     thread. Now one 256-thread group per row, and one 32-lane SIMD group with
     shuffles for rows up to 4,096 wide (the router). New test
     `resident_topk_wide_rows_match_host` (70,000 and 1,000 wide, ties across
     threads, k 1/8/37, NaN past 256); tie-break mutations caught.
   - `gptq_matmul`: `resident_gptq4` (m a multiple of 4): 16 outputs per
     256-thread group, 4 per thread from one uint4 load, 64 partial sums added
     in order; nibbles decode to q - 8 exactly by float bit tricks. Other m:
     `resident_gptq`, 32 outputs per group, 8 partial sums. Summation order
     depends only on n.
   - `matmul_f16t` (router, lm_head): one SIMD group per output, half4 loads,
     `simd_sum`.
   - Reductions with k <= 32 (the MoE combine) take one thread per output
     (`resident_reduce_narrow`).
   - Overlap: batches of 64 are committed without waiting, so the GPU runs
     while the CPU encodes (chunk sizes 256/128/64/32/16 gave 18.6/16.8/16.2/
     16.0/15.9 ms per token). Dispatches use a concurrent encoder with a
     memory barrier only before a dispatch that reads a buffer written since
     the last barrier; removing the barriers fails 2 VM tests and the layer
     test and generates token 0 throughout. Reading a result finishes its
     newest batch first, so one read is one wait.
7. Done 2026-11-25, the gate. Decode of the pinned model, all weights
   resident, M4 Pro 48 GiB, 5-token prompt, 32 decode tokens
   (`tests/qwen/bench_decode.py`), three runs: 14.2, 13.9, 14.0 ms per token
   (about 71 tokens/s), 1,494 dispatches and exactly 1 wait per token.
   Progression in ms per token: 5,800 (batch 10), 115.8 (unit 4), 70.1
   (parallel topk), 41.4 (matmul kernels), 31.2 (fusions), 23.7 (overlapped
   commits), 21.2 to 15.4 (gptq layout, chunk size, nibble decode), 14.0
   (overlapping dispatches). The 80 tokens/s target (A3) is not met; MLX-LM
   measured 90.3 on the same Mac (Accelana README). Remaining GPU time is
   about 13.4 ms per token, mostly `gptq_matmul` and the f16 lm_head (622 MB
   per token, a 2.3 ms bandwidth floor). `tests/test_qwen_model.py real`:
   QWEN_MODEL_PASS, same tokens, logits within 7.76e-05 of f64 on Lana's
   routing and 0 routing flips of 384 end to end (batch 10: 18), OOM below the
   weights. Checks: 355 VM tests (parallel and serial), Clippy on lana-vm,
   lana-bytecode (lana-cli fails only on a pre-existing lana-runtime lint in an
   untouched file), fmt, `git diff --check`, macOS suite 177/177; Linux x86_64
   (Docker, emulated) 321 VM tests and the warnings-denied check. Not run:
   ASan/TSan (C build gates) and long contexts (16 to 38 positions tested).

### 12. Expert streaming under a hard cap (2026-11-25)

Goal: run a model whose experts do not fit in device memory by streaming them
from disk through an opt-in cache with a hard byte budget (D047); without a
cache, D045's refusal stays the default. User decisions: per-expert immutable
tensors with an array form of `gptq_matmul` (not a mutable slab); misses bypass
the macOS file cache everywhere; validation is tests 1 to 5 below (no real
16 GB Mac). Picks measured beforehand on 64 greedy tokens: a per-layer LRU of
32 of 128 experts hits 82.4%, 48 hits 93.6%.

1. Done (approved): SPEC (`tensor_cache`, `cache_get`, array-form
   `gptq_matmul`, `cache` stats), BYTECODE host IDs 231 and 232, VM.md, D047.
2. Done: array form of `gptq_matmul`. The GPTQ kernels reach each expert
   through a table of buffer addresses (`gpuAddress`, `useResource`); only
   where weights are read changes, so results equal the stacked form bit for
   bit (tested on both kernels, CPU and Metal; forcing expert 0 fails it).
   Dispatches also keep their input buffers until completion. Measured: Metal
   already holds `useResource` buffers until the work completes, so removing
   that keep is not detectable; it stays so the guarantee is ours.
3. Done: `TensorCache` (`vm/rust/lana-vm/src/tensor_cache.rs`), a new opaque
   value kind, host calls, compiler names and a regenerated bootstrap. A miss
   reads the file straight into shared device memory with no CPU copy.
   Removing an entry drops only the cache's reference; an entry the program no
   longer holds frees its memory at once (measured on the heap).
4. Done: `--stats` reports `cache` totals (hits, misses, bytes loaded,
   evictions); exact counts in `tests/test_device_stats.py`.
5. Done: Qwen streaming mode. `qwen_load_layer(entry, dev, token, experts)`
   keeps the six stacked expert tensors on disk behind a per-layer cache of
   `experts` experts; `qwen_experts` reads each layer's picks (one wait per
   layer, 49 per token), fetches each distinct expert, and multiplies with the
   array form; streamed layers prefill one token at a time. Found and fixed:
   Lana frees arrays only when it collects cycles under memory pressure, so
   arrays holding removed entries kept about 930 MB per token charged and a
   run's peak depended on collection timing; `qwen_release` empties them once
   the layer's work is queued.
6. Done: tests.
   - Test 1 (`tests/qwen/test_stream.py`, machine-local): streaming with 8,
     32 and 48 experts per layer gives the resident tokens and 8 bit-identical
     logits rows.
   - Test 2: each streamed run fits non-expert weights plus its cache plus
     512 MiB (3,053, 5,726 and 7,508 MiB); the resident model is refused at
     7,508 MiB and streaming at 1,024 MiB, both `LANA_ERR_OOM`. A Rust
     property test checks held bytes never exceed the budget over 2,000 mixed
     requests.
   - Test 3: from Lana, `cache_get` reads a file, so queued work settles before
     it (D046) and no entry can be removed under queued work. A Rust test
     removes an entry while its product is queued; zeroing removed entries'
     memory (the mutation) makes it fail. `tests/test_tensor_cache.py`
     (registered) checks the same from Lana plus the error contract.
   - Test 4: each run's cache totals equal an LRU simulation of the picks it
     logged (8: 6,216 hits, 21,432 misses; 32: 15,888 and 11,760; 48: 16,434
     and 11,214).
   - Test 5 (`tests/qwen/bench_decode.py --stream E --prompt ...`, layer
     files evicted from the macOS file cache before each run), 32 decode
     tokens, ms per token:

     | Prompt | 32 experts | 48 | 64 |
     | --- | --- | --- | --- |
     | Write a short story about a robot | 247.9 | 181.0 | 164.2 |
     | def add(a, b): | 248.6 | 168.4 | 153.9 |
     | The main causes of the French Revolution were | 219.7 | 163.0 | 154.6 |

     4.0 to 6.5 tokens/s (MLX at 16 GB: 27.8). Hit rates 79 to 83% (32),
     88 to 90% (48), 90 to 91% (64). With the files left in the OS cache, 64
     experts runs at 62.8 ms per token: about 92 ms of the 155 is SSD reads
     (about 0.9 GB/s, one 786 KB or 24 KB read at a time, on a drive that
     reads about 5 GB/s), and about 49 ms is per-layer overhead (49 waits per
     token, one buffer allocation per miss, the fetch loop). Resident decode
     is unchanged at 13.9 ms per token.

   Checks: 363 VM and 28 bytecode tests, Clippy on lana-vm and lana-bytecode,
   fmt, `git diff --check`, macOS suite 178/178 including the byte-stable
   bootstrap. Not run: the wasm32 build (the local target fails to find
   `core`; the new code uses only portable file I/O outside macOS), Linux
   Docker, ASan/TSan.

### 13. Parallel expert reads (D048, 2026-11-25)

1. Measured first (timers in a scratch copy, not committed). Story prompt, 64
   experts, 165 ms per token: SSD reads 67 ms (92.5 MB at 1.4 GB/s, one
   region at a time), device waits 62 ms (14 ms of device work, the rest
   about 1 ms of idle per wait, 49 waits per token), interpreter 30 ms,
   file opens, allocations and cache bookkeeping 6 ms. The earlier "92 ms of
   SSD" estimate was wrong; batch 12's test 5 numbers were confirmed (164.7
   against 164.2).
2. Read probe (files evicted, file cache bypassed): splitting one region
   into 2 to 8 concurrent chunks is slower (0.8 to 1.0 GB/s); reading one
   expert's six regions together reaches 2.55 GB/s against 1.48 one at a
   time. A layer misses about one expert at 64 experts, so concurrency must
   span regions of different dtypes and shapes.
3. D048: `cache_get` accepts arrays of dtypes, shapes and offsets and returns
   an array of tensors, identical in tensors, cache state and totals to
   single calls in order. Every check runs first; the file is opened once
   per call; Metal misses are read on up to 4 threads; a failed read adds
   none of the call's misses. The single form is the array form with one
   region. The resolver types the result by the offset argument; bootstrap
   regenerated (fixed point at iteration 2).
4. The Qwen harness makes one `cache_get` call per layer instead of 48 and
   clears the returned array after distributing it (arrays are freed only at
   cycle collection).

   Checks: 367 VM tests (array form against single calls on CPU and Metal
   over 300 random calls, refusals before removal, a failed read adds no
   misses; mutations of the last two caught), Clippy, fmt,
   `tests/test_tensor_cache.py` with array-form cases, suite 178/178
   including the bootstrap, Qwen tests 1, 2 and 4 (cache totals unchanged
   from batch 12). Not run: wasm32, Linux Docker, ASan/TSan.

   Decode, 32 tokens, layer files evicted before each run, ms per token
   (batch 12 in brackets):

   | Prompt | 32 experts | 48 | 64 |
   | --- | --- | --- | --- |
   | Write a short story about a robot | 145.8 (247.9) | 106.2 (181.0) | 98.2 (164.2) |
   | def add(a, b): | 145.9 (248.6) | 102.6 (168.4) | 98.9 (153.9) |
   | The main causes of the French Revolution were | 129.9 (219.7) | 108.5 (163.0) | 95.7 (154.6) |

   6.9 to 10.4 tokens/s (MLX at 16 GB: 27.8).
5. Long streamed runs ran out of memory (300 tokens, story prompt, 64
   experts: LANA_ERR_OOM at token 117 under 9,290 MiB). Cause: each token's
   `concat` makes a longer KV copy, the old one stays in a dead array, and
   arrays are freed only by cycle collection. Above 75% of the limit only
   128-unit slices run; a full collection ran only before `ARRAY_NEW` or
   `OBJECT_NEW`, while tensor host calls and tensor arithmetic refused at
   the limit without collecting. A full cache keeps memory at about 95%, so
   the slices fell behind (non-cache memory 2,260 MiB and rising; with a
   forced collection per token, 1,744 MiB). Fix: a tensor host call or a
   BINARY instruction (not while autodiff records) refused with
   LANA_ERR_OOM runs one full collection and is retried once (VM.md). The
   300-token run now completes under the same limit.
   `tests/regression/gc_tensor_pressure_pass.lana` (registered) fails on the
   old VM at HOST_CALL and, with only the BINARY retry removed, at BINARY.
   Suite 179/179, 367 VM tests, Clippy, Qwen tests 1, 2 and 4 pass. Limit:
   when memory is within a few MB of the limit, the collection's own
   scratch can be refused and the retry does not happen (seen in a 128 MiB
   probe with 120 MiB live).

6. Long prompts ran out of memory resident: a prompt of 100 tokens or more
   failed with LANA_ERR_OOM under 17,408 MiB (50 tokens: 0.34 s). Since D046
   a prompt's work for all 48 layers queues before one wait, and queued work
   keeps every intermediate tensor charged. The OOM retry now also completes
   the thread's queued work (VM.md); results are unchanged and failures are
   still reported at the read. Natural-text prompt (README and AGENTS prose,
   one vocabulary entry per word), prompt step including the first logits
   row:

   | Prompt | Resident | Streamed, 64 experts |
   | --- | --- | --- |
   | 100 tokens | 0.68 s (148 tokens/s) | |
   | 300 tokens | 2.15 s (139 tokens/s) | |
   | 500 tokens | 3.81 s (131 tokens/s) | 45.9 s (10.9 tokens/s) |

   Streamed prompts run one token at a time (each token picks its own
   experts), so they cost as much per token as decode; chunked prefill is
   the next step. `tests/test_queued_pressure.py` runs
   `tests/regression/gc_queued_device_pass.lana` (a 400-operation device
   chain under 128 MiB); without the completion it fails at BINARY. Suite
   180/180. Resident decode measured 16.0 to 16.1 ms per token with and
   without the retries (machine drift from 13.9; the retries run only on
   OOM).

7. Chunked streamed prefill (harness only): the prompt goes through in
   chunks of floor(cache experts / top_k) tokens (8 at 64 experts, 4 at 32,
   1 at 8), so a chunk's picks per layer never exceed what the cache holds
   and one call never removes an expert it needs. Qwen tests 1, 2 and 4 pass
   (bit-identical; cache totals match the simulation, with fewer hits at 32
   and 48 because a chunk fetches a repeated expert once). 500-token
   natural prompt: 64 experts 18.5 s (27.0 tokens/s, was 45.9 s); 32
   experts 50.3 s (9.9 tokens/s, chunks of 4).

8. Chunked resident prefill (harness only): resident prompts go through in
   chunks of 512 tokens, so one layer's [T, top_k, hidden] activations stay
   bounded. A 4,000-token prompt refused with LANA_ERR_OOM before; now 4,000
   and 8,000 tokens run. 1,000-token prompt plus 8 tokens: tokens and logits
   rows identical to the unchunked run. Resident, measured per decoded token:

   | Context | Prompt | Decode |
   | --- | --- | --- |
   | 1,000 tokens | 7.3 s (138 tokens/s) | 31 ms |
   | 4,000 tokens | 60.6 s (66 tokens/s) | 87 ms (same at a 32 GiB limit) |
   | 8,000 tokens | 233 s (34 tokens/s) | 183 ms |

   A dependent chain of 48 layers at 4,000 keys: attention 72.9 ms, KV
   concat 22.5 ms, both 77.9 ms per token. Attention (one thread per query
   and head) is the cost; independent calls overlap on the GPU and
   undercount it about 3.6 times.

9. Split attention (VM only, no contract change): a row's keys are taken in
   fixed 256-key slices. When the partials ([m, z, a[0..d]] per row and
   slice) fit in 16 MiB, one 256-thread group runs per (row, slice) and a
   second kernel folds the slices in key order; otherwise (long prompts) one
   group per row walks the slices. Both share the slice and fold code with
   explicit fma, so decode equals the whole sequence bit for bit; the
   scratch is charged like an output. Rust test: a Qwen-layout case with
   1,100 keys (whole sequence one group per row, each step split); a
   combine-only rounding mutation was caught. numpy bounds unchanged (worst
   0.105); real model passes (logits 7.8e-05 of f64). The 1,000-token
   prompt's 8 generated tokens are unchanged. Resident:

   | Context | Prompt | Decode (was) |
   | --- | --- | --- |
   | 1,000 tokens | 6.3 s (158 tokens/s) | 23 ms (31) |
   | 4,000 tokens | 54.5 s (73 tokens/s) | 46 ms (87) |
   | 8,000 tokens | 212 s (38 tokens/s) | 80 ms (183) |

   Chain at 4,000 keys: attention 14.7 ms (72.9), KV concat 20.8 ms. The
   first decoded token is 70 to 90 ms slower than the rest (not examined).

10. Blocked KV cache (D049): `attention` takes arrays of key and value
    blocks, identical to the joined form. On Metal, blocks whose rows (all
    but the last) are multiples of 256 are read in place through a table of
    each 256-key slice's first key and value row; others are joined first.
    The harness cache is an array of blocks: rows join the last block until
    it reaches a multiple of 256, then a new block starts, so an append
    copies one block, not the cache. Rust test: blocks equal the joined
    form bit for bit (aligned and unaligned, split and one-group kernels,
    CPU and Metal) plus the error cases; a table key/value swap mutation
    was caught. The 1,000-token run's output hash is unchanged
    (073b9b6d47ac23de). Resident:

    | Context | Prompt | Decode (was) |
    | --- | --- | --- |
    | 1,000 tokens | 6.5 s (155 tokens/s) | 22 ms (23) |
    | 4,000 tokens | 50.2 s (80 tokens/s) | 29 ms (46) |
    | 8,000 tokens | 186 s (43 tokens/s) | 39 ms (80) |

11. Grouped query heads (VM only): unsplit attention runs one group per
    (token, KV head) for all of its query heads (at most 8), reading each
    key and value row once; every head's arithmetic and order are
    unchanged, so rows equal the other kernels' bit for bit (both Rust
    tests pass with it on the prompt path; a final-divide mutation was
    caught; the 1,000-token hash is unchanged). Prompts: 8,000 tokens 167 s
    (186), 4,000 tokens 51.5 s (50.2), 1,000 tokens 7.0 s (6.5, possibly
    noise). Attention alone for one 512-token chunk over 48 layers: 0.6 s
    at 512 keys, 7.4 s at 4,096, 14.9 s at 8,000, so attention is about
    120 s of the 8,000-token prompt, at roughly 0.2 TFLOPS (estimate).
    Parked: attention on the simdgroup matrix units; decode would have to
    use the same matrix arithmetic (a padded query tile) to stay bit for
    bit equal to prompts.

12. One weight format (D050): `safetensors_index(path)` (host ID 233)
    validates a safetensors header and returns name -> [dtype, shape, file
    offset]; it parses the outer object itself with a name set (37,491
    names; Map::set's scan would be quadratic) and charges the header to the
    memory limit. `checkpoint.py lana` converted the stacked files into
    ~/.cache/lana-gpu/lana/model.safetensors (16,690,293,320 bytes): per layer
    its non-expert tensors, then each expert's six tensors adjacent
    (`model.layers.L.mlp.experts.E.{gate,up,down}.{qweight,scales}`), then
    `model.{embed,lm_head,norm}`; each stacked file was read back byte for
    byte before it was deleted (disk was 96% full). `qwen_load_model` reads
    the index once; resident layers hold per-expert arrays (gptq_matmul's
    array form), streamed layers a per-expert entry table. Results: the real
    model test output is identical to the stacked-layout baseline; the
    1,000-token run hashes 073b9b6d47ac23de resident and streamed at 64,
    as before; test_stream passes at 8/32/48. Contract test: 19 error
    cases. Loading took 13.7 s (9.6 with 49 stacked reads). Short-prompt
    decode measured 24.5 to 27.9 ms with busy GUI apps; A/B runs in the same
    conditions showed no cause in the format (stacked vs per-expert
    gptq_matmul: 5.8 vs 4.9 ms per 144 calls), the blocked KV cache (27.6 vs
    27.9) or grouped heads (24.8 off vs 24.5 on). Not re-measured on a quiet
    machine.
    The pre-long-context VM (6bf7378e) on the same harness, alternating:
    23.4 and 25.5 ms against 24.3 and 24.1, so the VM changes did not slow
    decode. Load profile from a cold file cache: header 0.34 s, expert
    table 0.73 s, 36,864 expert reads 3.24 s, uploads 6.33 s.

13. Loading through cache_get (measured, not adopted): one array-form
    cache_get per layer through a cache holding every expert loads the
    model in 4.2 s instead of 8.8 s (peak footprint 18.44 vs 18.41 GB), with
    identical output, but decode alternated 29.4 and 30.9 ms against 27.7
    and 28.0 with the upload loader, likely because cache_get's buffers are
    shared rather than private (not proven). Kept the upload loader.
    Parked: load through cache_get, then copy into private buffers on the
    device; streamed decode may gain from the same copy.

14. Matrix-unit attention (D051): for head widths 64, 128 and 256, one
    32-thread simdgroup per (token, KV head, tile of 8 query heads) computes
    each 256-key slice's scores and weighted values as 8x8 matrix products
    (f16 keys and values multiply the f32 query directly); a slice's last
    partial tile is copied with zeros past the position, so later keys are
    never read. Split (decode) and unsplit (prompt) forms share the slice
    code and attention_fold, so both Rust bit-for-bit tests pass unchanged; a
    third case adds 12 query heads per KV head (a padded tile), head width 64
    and f32 keys. A final-divide mutation was caught. Standalone, one
    512-token chunk at 8,192 keys: 356 ms -> 25 ms; 8K prompt attention over
    48 layers 141 s -> 10 s. Real model, old and new binaries alternating on
    the same machine:

    | Run | Old | New |
    | --- | --- | --- |
    | 8,000-token prompt | 169-174 s | 52 s |
    | Decode after 8,000 | 39.4 ms | 29.8 ms |
    | 1,000-token prompt | 7.0 s | 5.3 s |
    | Decode after 200 | 27.3 ms | 25.2 ms |

    Tokens are identical (1,000-token: [2025,2169,9544,1598,659,659,2169,9544];
    8,000-token: [323,943,448,279,4024,659,362,501]); logits change in the
    last bits, so the 1,000-token hash is now d2bd79b95a148c3b (was
    073b9b6d47ac23de), resident and streamed at 64.

15. Accelana weights, part 1 (D052): `affine_matmul(x, w, scales, biases[, slots])`
    (host ID 234) takes MLX's 4-bit layout as Accelana stores it (u32
    `[m, n/8]`, bf16 scales and biases `[m, n/64]`, `w = scale * q + bias`),
    with the stacked, per-slot and array forms of `gptq_matmul`; `read_tensor`
    and `cache_get` read bf16. Metal kernel `resident_affine`: a 64-thread
    group per 8 outputs, each lane's x chunk reused for 4 outputs. Checks:
    Rust host and Metal equal an independent decode bit for bit (exact
    inputs), list = stacked, one row = that row of three, bad slots fail
    alike; `tests/test_affine_matmul.py` against numpy (bf16 bytes read from
    a file and through `cache_get`) and, when `mlx` imports, against
    `mx.quantized_matmul` on `mx.quantize` output; 20 queued calls wait once.
    Mutations caught: bias term in the kernel and on the host, scale index,
    missing effect-free entry (one wait per call). Micro-benchmark, 8 slots
    of 768 x 2048 from 128 experts: affine 22-25 us per call, GPTQ 22-29 us.
    Not done yet: loading Accelana's `manifest.json`/`weights-*.bin`, the
    quantized embedding lookup, bf16 norm and router weights (`rms_norm`
    takes f16/f32), and a real-layer comparison with Accelana's MLX engine.

16. Accelana weights, part 2: `tests/qwen/accelana.lana` reads Accelana's
    `manifest.json` (accelana-weights v1: qwen3_moe, 4 bits, group 64) and
    returns `[path, dtype, shape, offset]` entries and each layer's expert
    table (nine entries, gate/up/down x weight/scales/biases, inside the
    expert's byte range, so one array-form `cache_get` reads an expert). The
    manifest is untrusted: file names must be plain and listed, dtypes known,
    byte counts match shapes and stay inside the listed file size. Not
    checked: the files' SHA-256 digests (Accelana's pull verifies them).
    Parsing the 14.6 MB manifest first took 11 s and its 55,000 lookups 6 s;
    three VM fixes brought the whole load to 2.6 s (0.5 s parse): linear
    `json_parse` objects and map copies, an amortized string-table sweep,
    and a heap-charged hash index for maps of 32+ entries. Peak memory for
    the parsed manifest is about 0.9 GB (`--memory-limit-mib 2048`; 512 is
    the least that parses it). `tests/test_accelana_manifest.py` covers a
    synthetic model and 17 refusals; `... real` validates all 48 x 128
    experts of the Instruct-2507 q4 model.

17. bf16 weights converted at load: `accelana_load_layer` returns the four
    norms as f32 (exact) and the router as f32 `router_t` `[hidden, experts]`,
    stored transposed and contiguous: a transposed f32 view in `matmul` is
    read back to the CPU (262,144 reads per call measured), the contiguous
    transpose is one Metal product. Attention projections load as affine
    `[w, scales, biases]` triples. Checked on CPU and Metal against the bf16
    bytes, including values outside f16's range; on Metal the CPU reads only
    printed values. Next: qwen_layer calls `affine_matmul` and `router_t`
    for Accelana layers, and the 4-bit embedding lookup.

## Decisions after batch 10

These are approved planning decisions, not implemented behavior. Each moves to
`docs/maintainers/DECISIONS.md` as a numbered entry when it is implemented.

### Weight format: safetensors, not ONNX (decided 2026-11-25)

**Choice:** Lana's weight format for Accelana is safetensors with a
Lana-defined layout (each expert stored as one contiguous block). The model
program stays in Lana source.

**Explored:** ONNX as the weight and model format. Both formats can read one
tensor by byte offset (ONNX through external data, safetensors through its
header), so partial loading does not separate them. ONNX also carries the
model as a graph; its 4-bit and MoE operators (`MatMulNBits`, `MoE`) are ONNX
Runtime extensions, not core ONNX, as understood on 2026-11-25 (not re-checked
against the current standard).

**Reason:** with safetensors, the program, the weights and the MoE behavior are
all written in Lana and owned by this project, instead of being defined by an
external graph format and its runtime's operator set.

**Tradeoff:** other runtimes cannot load Lana-format models directly. ONNX
export for interoperability (for example Qualcomm AI Hub) remains possible
later. Revisit if released models must run outside Lana.

## Model requirements already gathered

Target: original `Qwen/Qwen3-30B-A3B`, retrieved revision
`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`; revalidate when pinning artifacts.

- 48 layers; hidden width 2,048.
- 32 query heads, four KV heads, head width 128; query projection width 4,096.
- 128 experts per layer, eight selected per token, expert intermediate width 768.
- SiLU-gated experts, RMSNorm, RoPE, causal grouped-query attention.
- Vocabulary 151,936; untied input/output embeddings.
- Original BF16 tensor payload: 61,064,245,248 bytes, about 56.87 GiB.
- BF16/FP16 KV cache: 96 KiB per token per sequence; 0.375 GiB at 4,096 tokens.
- Four-bit weights: the GPTQ-Int4 checkpoint pinned in batch 2, slice 1.
  File size is not total runtime memory, and four-bit weights do not imply
  four-bit cache or activations.

Sources: [configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json),
[weight index](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/model.safetensors.index.json),
[versioned reference implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py).

## Resume pointers

- `docs/research/lana-gpu-backend-feasibility.md`: original investigation and
  implementation checkpoint; earlier status claims are time-scoped.
- `vm/rust/lana-vm/src/value.rs`: `TensorStorage`.
- `vm/rust/lana-vm/src/tensor.rs`: `resident_result`, resident dispatch and tests.
- `vm/rust/lana-vm/src/metal.rs`: `ResidentBuffer`, synchronous compute and probes.
- `vm/metal/matmul.metal`: matmul, `resident_unary`, `resident_binary` and `resident_reduce`, `resident_gather` and `resident_cast_f16_f32` kernels.
- `vm/rust/lana-vm/src/vm/tensors.rs`: transfer handling.
- `vm/rust/lana-vm/src/vm.rs`: storage-aware clone integration.
- `tests/test_metal_resident.py`, `tests/regression/metal_resident_chain.lana`,
  `tests/cases.json`: source execution regression.

Inspect Git status and current source before resuming. Do not reset, overwrite or
stash unrelated work. Batches 1 to 5 and 4b are closed. Batches 1 to 6 and 4b are closed. Batches 1 to 7 and 4b are closed. Batches 1 to 8 and 4b are closed. Batches 1 to 10 and 4b are closed; the ten-batch Metal plan is complete.
