# Lana GPU backend handoff

Updated 2026-11-19. This is a continuation guide; the detailed batch plan and
recorded evidence are in [LANA_GPU_BACKEND.md](LANA_GPU_BACKEND.md).

## Goal and scope

Build Lana's own hardware-independent GPU execution backend while preserving its
runtime, language semantics, tensor contracts, capability checks and memory
accounting. Qwen3-30B-A3B supplies concrete requirements and an eventual execution
acceptance test. Building a model product is not the objective.

Metal is the first backend. The ten-batch plan ends at Metal full-model acceptance;
Vulkan and optional CUDA/HIP backends are subsequent work. Do not substitute
PyTorch, MLX, ggml or llama.cpp for Lana's runtime. Independent references are fine.
Four-bit weights: `Qwen/Qwen3-30B-A3B-GPTQ-Int4` at revision `9b534e43...`
(chosen 2026-11-20). Its decode contract is in LANA_GPU_BACKEND.md under batch 2,
slice 1. Do not assume other four-bit formats share that contract.

## Preserve the workspace

Committed on `dev-4.3.0` (2026-11-21, user-authorized): `fb10cb6d` holds the
documentation reorganization and `099c4f7f` the GPU work through batch 4, `ea688038` batch 4b, and `a9d4f862` batch 5. Only
these notes, `LANA_GPU_BACKEND.md` and `docs/research/` remain untracked. Do not
reset, broadly stage, commit, clean or reapply the stash without explicit
authorization.
Stash `9e53f7efd91f76ced46b32a1583e35ea7dc5dee0` was already restored with its
index and remains retained as a backup. Do not confuse it with current progress.

Read the current AGENTS.md. The staged documentation reorganization places
semantic authorities in `docs/authority/`: semantics, SPEC, BYTECODE, then VM;
syntax changes additionally require SYNTAX. No language changes are planned.

The user requests bounded implementation slices and a stop after each verified
slice. A handoff is not permission to execute all remaining batches. Avoid large
benchmarks, full-model downloads, deliberate memory exhaustion and dependency
installation without a concrete authorized need.

## Completed batch-1 work

1. Synchronous contiguous FP32 rank-two Metal matmul and ReLU execute through
   Lana's existing runtime. Results retain authoritative shared Metal storage.
2. The source chain upload → matmul → ReLU → matmul → to_cpu returns
   `[[11], [0]]`. Tensor instrumentation records three dispatches, nine buffer
   allocations, 56 upload bytes and zero intermediate scalar host reads. These
   are software counters, not bus-traffic measurements.
3. Boundary tests cover shapes, empty/odd dimensions, mixed devices, special
   values, aliases/views, memory budgets and pre-submission rejection. Empty
   allocations use charged four-byte backing; explicit readback packs views.
4. Nullable buffer allocation is checked before constructing Rust owners.
   Injection covers upload, resident output/status and legacy matmul buffers.
5. Both dispatch paths accept only completed command status. One-shot test-only
   failure injection runs after actual submission and completion. Tests cover
   resident matmul, ReLU, explicit GPU matmul, untouched legacy destination,
   restored heap accounting, owner release, VM error propagation and recovery.

6. Queue, command-buffer and encoder creation are checked for nil (2026-11-19).

Latest recorded checks on Apple M4 Pro (48 GiB), 2026-11-19: 326 VM library
tests passed. Clippy with warnings denied, the CLI build, the source Metal
regression, and the diff and format checks passed. A Linux x86_64 container
passed 319 tests and a check with warnings denied. This is a working-tree
checkpoint, not release qualification. The session logs were temporary and are
not kept.

7. View/clone audit done 2026-11-20. Writes: every `tensor_set_*` target is a
   fresh host tensor, so `TensorStorage::Metal`'s panicking `DerefMut` is
   unreachable. Views: resident dispatch gates on `resident_contiguous`, so
   strided/offset views take the CPU path. Fixed one regression:
   `tensor_cholesky_solve` and `tensor_copy_contiguous` emit `device = Metal`
   without a `metal_buffer`. Resident matmul/ReLU then failed with
   `UnsupportedOperation`. `resident_contiguous` now requires a buffer, so those
   tensors take the CPU path and are promoted. Test:
   `metal_device_output_without_buffer_feeds_resident_ops`. 327 VM tests,
   Clippy, the CLI build, the Metal regression, and the fmt and diff checks passed.

8. VM-level counters verified 2026-11-20. Test `metal_resident_chain_vm_counters`
   (`vm.rs`) runs the `metal_resident_chain.lana` chain through VM host calls
   (`shared_information`, `grant`, `tensor`, `tensor_to_device`, `tensor_matmul`,
   `tensor_relu`, `tensor_to_cpu`). It returns `[[11], [0]]` with the same counters
   as the tensor-level test: 3 dispatches, 9 allocations, 56 upload bytes. Metal
   reads are exactly 2, both from the explicit `to_cpu` readback of the output.
   No intermediate reads occur. 328 VM tests, Clippy, and the fmt and diff checks
   passed.

Batch 2, slice 1 is done (2026-11-20). The checkpoint is pinned and the GPTQ
storage and decode contract is written and checked against BF16 samples. See
LANA_GPU_BACKEND.md.

Batch 2, slice 2 is done (2026-11-20): the precision policy (F32 activations
and accumulation, F16 KV cache, F64 reference on the same GPTQ weights) and the
contract for each operation are in LANA_GPU_BACKEND.md.

Batch 2 is closed (2026-11-20). The user approved the stacked expert layout
and numpy as a test-only reference dependency (LANA_GPU_BACKEND.md, slice 3).

Batch 3, slice 1 is done (2026-11-21): there is now one fast-math-off shader
compile site. The slice plan is in LANA_GPU_BACKEND.md under "Batch 3 progress".
It makes existing host calls resident and adds no new operation and no SPEC
change.

Batch 3, slice 2 is done (2026-11-21): resident `add`, `sub`, `mul` and `div`
with broadcasting. Metal flushes F32 subnormals to zero; this is measured and
documented in LANA_GPU_BACKEND.md.

Batch 3, slice 2b is done (2026-11-21). SPEC now states the Metal subnormal
flush (decision D037). The host `number - tensor` and `number / tensor` operand
swap and the scalar dtype rounding are fixed. Tensor-scalar operations are
resident. The full suite passed 164 of 164.

Batch 3, slice 3 is done (2026-11-21): resident `exp` and `sqrt`. Frozen
bounds: `exp` 2 ulp (measured 1.52), `sqrt` 0.5 ulp (correctly rounded). The
full suite passed 164 of 164.

Batch 3, slice 4 is done (2026-11-21): resident `sum`, `mean`, `max` and `min`
along the last axis, within the batch-2 summation bound. SPEC now states that
Metal `exp`, sums, means and matmul may differ from the CPU by f32 rounding
(D038, approved).

Batch 3, slice 5 is done (2026-11-21): resident `softmax` along the last
axis, within a bound derived from slice 3 (at most 0.47 of it on normal
results).

Batch 3, slice 6 is done (2026-11-21): resident `gather` (axis 0, F16 or F32
table, F32 ids) and resident F16-to-F32 `cast`, bit-exact apart from NaN
payloads.

Batch 3 is closed (2026-11-21). Slice 7 composed RMSNorm and SiLU in Lana
source and checks them against numpy f64 (`tests/test_metal_rmsnorm_silu.py`),
using a new zero-copy resident `reshape`. The full suite passed 165 of 165.
SPEC D038 now also names `softmax` (approved).

Batch 4 is planned in seven slices (LANA_GPU_BACKEND.md, batch 4 plan). Slice 1
is done: SPEC now defines a storage-only `u32` dtype and `gptq_matmul`, recorded
as D039 (approved 2026-11-21).

Slice 2 is done: the host `u32` dtype, with a single rejection guard and
`tests/test_tensor_u32.py`; the full suite passed 166 of 166.

Slice 3 is done: host `gptq_matmul` (host ID 223) with its stacked-expert form,
compiler wiring, a regenerated bootstrap, and `tests/test_gptq_matmul.py`.

Slice 4 is done: the Metal `resident_gptq` kernel for the dense form, checked
against numpy at n = 2048.

Slice 5 is done: the Metal stacked-expert form, with GPU slot checks that match
the host's errors.

Slice 6 is done: `matmul(x, transpose(w))` with an f16 weight runs resident
(`resident_matmul_f16t`), for the router and `lm_head`.

Batch 4 is closed (2026-11-21). The gate passed: one real checkpoint tensor
(layer 0 `k_proj`, 552,960 bytes by range read) agrees with an independent numpy
decode on CPU and Metal; non-finite scales match across devices; macOS 167/167
and Linux 320 VM tests passed.

Batch 4b (device interface and continuous GPU oversight) was inserted before
batch 5; see LANA_GPU_BACKEND.md.

Batch 4b slice 1 is done: SPEC, VM.md and D040 define continuous GPU oversight.

Batch 4b slice 2 is done: neutral device names; `promote_device` and
`device_dispatch` are the only upload and dispatch sites. The legacy
`gpu_matmul`, which reached the GPU without a capability, is retired (D041).

Batch 4b slice 3 is done: device tensors retain their `gpu` capabilities and
every device operation re-checks them. SPEC now says reads into host values stay
allowed after revocation (approved).

Batch 4b is closed (2026-11-21): macOS 168/168 suite and 338 VM tests; Linux
319 VM tests and the warnings-denied check passed.

Batch 5 is planned (LANA_GPU_BACKEND.md, batch 5 plan).

Batch 5 slice 1 is done: SPEC defines `concat`, `rope` and `attention` (D042).

Slice 2 is done: resident f16 cast and `concat`, compiler wiring for all three
built-ins, and a fix for double rounding in the host F16 conversion.

Slice 3 is done: q/k norm at head shape, composed from existing resident ops.

Slice 4 is done: `rope` on host and Metal, checked against numpy.

Slice 5 is done: `attention` on host and Metal; incremental equals whole sequence bit
for bit.

Slice 6 is done: the KV cache composed in Lana source, with Qwen's limits in
harness functions.

Batch 5 is closed (2026-11-21): macOS 171/171 suite and 345 VM tests; Linux 320 VM
tests and the warnings-denied check passed.

Batch 6 is closed (2026-11-22, commit `0a33a2f0`): macOS 173/173 suite and 346 VM tests;
Linux 320 VM tests and the warnings-denied check passed.

Batch 7 is closed (2026-11-22, commit `39dce859`): macOS 176/176 suite and 348 VM tests;
Linux 321 VM tests and the warnings-denied check passed.

Batch 8 is closed (2026-11-22, commit `7ff7f62a`): macOS 176/176 suite and 350 VM tests;
Linux 321 VM tests and the warnings-denied check passed.

Batch 9 is closed (2026-11-22, commit `69dd4411`): layer 0 of the pinned checkpoint, loaded by
`tests/qwen/checkpoint.py` (cache `~/.cache/lana-gpu/`, 433 MB), runs on CPU and Metal through
`tests/test_qwen_layer.py <cli> real`; all stages agree with f64 on identical GPTQ weights; BF16
difference reported separately. macOS 176/176 suite and 350 VM tests; Linux 321 VM tests.

Batch 10 is closed (2026-11-22): all 48 layers of the pinned checkpoint run on
Metal from a converted 15.6 GB copy in `~/.cache/lana-gpu/stacked`
(`python3 tests/qwen/checkpoint.py`), through `tests/qwen/qwen_model.lana` and
`tests/test_qwen_model.py <cli> real`. "The capital of France is" generates " Paris. The capital";
every stage of every layer within bound; logits within 8.6e-5 of f64 on Lana's routing; cached equals
whole bit for bit. macOS 177/177 suite and 350 VM tests; Linux 321 VM tests.

Batch 11 is done (2026-11-25, uncommitted): queued device work with one wait per
decode token, `rms_norm` and `silu_mul` built-ins (host IDs 229, 230, D046), and
faster kernels. Decode is about 14 ms per token (71 tokens/s) with all weights
resident; the 80 tokens/s target is not met. Record: LANA_GPU_BACKEND.md batch 11.

Batch 12 is done (2026-11-25, uncommitted): expert streaming through an opt-in
`tensor_cache` with a hard byte budget (host IDs 231, 232, D047) and an array
form of `gptq_matmul`. Streaming gives the resident tokens bit for bit; decode
is 4.0 to 6.5 tokens/s with honest SSD reads. Record: LANA_GPU_BACKEND.md batch 12.

**Resume here:** batch 13 (D048, parallel expert reads) is built and
uncommitted on top of uncommitted batch 12: streamed decode 95.7 to 98.9 ms
per token at 64 experts (was 154 to 164). Long streamed runs no longer run
out of memory: tensor host calls and BINARY collect once and retry on OOM
(VM.md), and the retry also completes queued device work, so resident prompts of 500 tokens work (3.8 s). Streamed prompts go through in chunks of floor(cache experts / top_k) tokens: 500 tokens in 18.5 s at 64 experts (was 45.9 s). Remaining streaming
costs at 64 experts: about 1 ms of device idle per layer wait (49 per token)
and the SSD. Then the Accelana roadmap items 4 to 7: one Lana weight format
(safetensors, decided), long context, the Accelana engine interface, gpt-oss.
The batch 6 to 10 slice records are in `LANA_GPU_BACKEND.md` under each batch.
New device code must go through `promote_device`/`device_dispatch` and
`inherit_device` so revocation keeps working.

## Non-macOS validation: done 2026-11-19

Docker `rust:1.98.1-bookworm` (Linux x86_64, emulated): 319/319 VM lib tests
passed (325 minus six macOS-gated Metal tests). Warnings-denied check and CLI
build passed. No code changes were needed. Gaps: no Linux Clippy, and no native
aarch64 Linux or Windows run. Details are in LANA_GPU_BACKEND.md. The next
bounded action is the batch-1 review below.

## Finish batch 1 before batch 2

Review the complete GPU diff separately from unrelated staged work. Done
2026-11-19: queue, command-buffer and encoder creation are now checked for nil
(326 VM tests; see LANA_GPU_BACKEND.md). Both remaining review questions were
closed on 2026-11-20 (items 7 and 8 above). This is a working-tree checkpoint,
not merge readiness or release qualification.

Run affected tests after changes. Useful commands:

```bash
cargo test --locked -p lana-vm --lib
cargo clippy --locked -p lana-vm --all-targets -- -D warnings
cargo build --locked -p lana-cli
python3 tests/test_metal_resident.py target/debug/lana
cargo fmt --all --check
git diff --check
```

The Python check requires macOS for actual Metal coverage. Keep functional POC,
merge readiness and release qualification distinct. Record a small bounded
performance baseline only after correctness, with a stated workload and cap.
No speedup has been established. Actual device loss, physical driver allocation
release and physical exhaustion have not been tested.

## Remaining implementation batches

Use the detailed acceptance gates in LANA_GPU_BACKEND.md; stop after each batch.

| Batch | Deliverable | Acceptance boundary |
|---|---|---|
| 2 | Exact operation, shape, layout and precision contracts | Pin checkpoint metadata and packed formats; define independent references and tolerances |
| 3 | Resident elementwise, reductions, RMSNorm, SiLU, softmax, gather and layouts | Numerical/reference agreement, bounds, residency and cleanup |
| 4 | Quantized matmul for agreed formats | Independent block decoding, dense/expert layouts and malformed metadata checks |
| 5 | Attention, RoPE and KV-cache primitives | Whole-sequence/incremental agreement; masking, bounds and lifetime |
| 6 | MoE routing, top-k, expert selection and weighted accumulation | Ties, repeated selections, invalid indices and reference agreement |
| 7 | Synthetic Qwen-shaped layer in a thin harness | Intermediate/reference agreement, first small then representative dimensions |
| 8 | Capacity, reuse and bounded cache growth | Stable repeated memory use, clean failure and full-model resource budget |
| 9 | Real checkpoint layer | Pinned narrow loader, identical quantized reference weights and intermediate agreement |
| 10 | Full-model execution acceptance | Approved resource plan, fixed tokens, short decode, reference logits and cached/uncached agreement |

Do not jump from isolated operators to a full checkpoint download. Model loading,
composition and generation policy belong in a narrow acceptance harness outside
the backend. Keep the full expert set and target routing semantics; shrinking a
synthetic test is not evidence of full-model execution.

## Source pointers

- `vm/rust/lana-vm/src/value.rs`: TensorStorage and tensor ownership.
- `vm/rust/lana-vm/src/tensor.rs`: resident_result, dispatch and resident_tests.
- `vm/rust/lana-vm/src/metal.rs`: checked_buffer, completed, ResidentBuffer,
  legacy metal_sgemm and test probes.
- `vm/metal/matmul.metal`: FP32 matmul, unary (exp/sqrt/relu), binary, reduce, gather and F16-cast kernels.
- `vm/rust/lana-vm/src/vm/tensors.rs`: device transfers and host calls.
- `vm/rust/lana-vm/src/vm.rs`: clone integration and
  metal_completion_failure_reaches_vm.
- `tests/regression/metal_resident_chain.lana`, `tests/test_metal_resident.py`,
  `tests/test_metal_rmsnorm_silu.py`, `tests/cases.json`: source-level regression.
- `docs/research/lana-gpu-backend-feasibility.md`: original architecture study;
  historical implementation claims must be read with their dates.

Pipeline/queue reuse, temporary host-output removal, asynchronous scheduling,
fusion and broad operator coverage are not established by the current POC.
Preserve the working vertical slice and add only what the next acceptance gate needs.
