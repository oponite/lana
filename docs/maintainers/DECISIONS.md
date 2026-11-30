# Implemented decisions

This ledger preserves why established Lana behavior exists after retirement of
the proposal archive. It is historical and non-normative. The authority order
in `GOVERNANCE.md` controls; change the highest applicable specification before
changing an implementation.

Current implemented boundaries used by this ledger are fixed bootstrap count
`2000`, dedicated `FORCE` and `BOOTSTRAP` instructions, no shipped `std/ml`
module, named `train`, `infer`, `gpu`, `ffi`, and `net` capabilities, the REPL
commands documented in `docs/authority/SPEC.md`, and the Rust-only runtime.

| ID | Implemented decision | Current authority |
| --- | --- | --- |
| D001 | Add `probability(p)` as exact shorthand for a zero-disposition STATE. | `docs/authority/SPEC.md` |
| D002 | Provide read-only deterministic STATE_DIST inspection as JSON and DOT. | `docs/authority/SPEC.md` |
| D003 | Emit LABC v2 by default while retaining published-version loading. | `docs/authority/BYTECODE.md` |
| D004 | Add immutable tensors, broadcasting, views, reductions, and explicit CPU/Metal matrix backends. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D005 | Expose validated density operators, POVMs, channels, observables, and their linear-algebra operations. | `docs/authority/SPEC.md`, `docs/authority/semantics.md` |
| D006 | Make training return auditable parameters, step history, and replay state from explicit initial parameters. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D007 | Differentiate supported STATE-tensor operations without weakening STATE validity. | `docs/authority/SPEC.md`, `docs/authority/semantics.md` |
| D008 | Represent tensor prediction uncertainty explicitly and propagate it through supported operations. | `docs/authority/SPEC.md` |
| D009 | Add bounded MCMC, variational, and sequential Monte Carlo inference descriptors and results. | `docs/authority/SPEC.md` |
| D010 | Support explicit incremental training updates over recorded training state. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D011 | Use the derivation DAG for pure reverse-mode `grad` and `vjp`. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D012 | Gate training, inference, GPU transfer, FFI, networking, and execution with explicit capabilities. | `docs/authority/SPEC.md` |
| D013 | Check model-graph shapes through ordinary typed ADTs and exhaustive matching. | `docs/authority/SPEC.md` |
| D014 | Record complete run state for deterministic replay and explicit resume. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D015 | Add bounded lazy relational datasets with persistence and provenance. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D016 | Reserve `std/` for source-level standard modules over explicit host calls. | `docs/authority/SPEC.md` |
| D018 | Add capability-gated bounded native-library calls without creating a public Lana C ABI. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D019 | Add capability-gated sockets and HTTP with verified TLS and explicit nondeterminism. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D020 | Add a stateful error-recovering REPL over the normal compiler and VM. | `docs/authority/SPEC.md` |
| D021 | Add deterministic text, Unicode, formatting, and bounded regular-expression operations. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D022 | Add immutable sets, lazy generators, comprehensions, and iterators. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D023 | Add deterministic native JSON plus explicit CSV file operations. | `docs/authority/SPEC.md` |
| D024 | Add cold futures and a deterministic single-threaded async event loop. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md`, `docs/authority/VM.md` |
| D025 | Expose the Rust compiler and VM through bounded WebAssembly `check` and `run` bindings. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D026 | Adopt the language design charter and review questions. | `docs/authority/SYNTAX.md` |
| D027 | Add explicit f32, f16, and bf16 tensor storage and precision rules. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D028 | Add explicit tensor-device transfer and resident Metal execution for supported tensor and training operations. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D029 | Bind execution plans to opaque origin capabilities, authorization, and durable receipts. | `docs/authority/SPEC.md` |
| D030 | Preserve distinct definite, possibility, distribution, joint, and path Information forms. | `docs/authority/semantics.md`, `docs/authority/SPEC.md` |
| D031 | Make the Rust implementation canonical and retire the public C distribution and ABI. | `docs/authority/VM.md` |
| D032 | Add application-driven durable future messages with atomic, idempotent transitions. | `docs/authority/SPEC.md` |
| D033 | Add process-local persistent live programs with named registrations and atomic observations. | `docs/authority/semantics.md`, `docs/authority/SPEC.md` |
| D034 | Reuse immutable autodiff provenance strings without changing observable behavior. | `docs/authority/VM.md` |
| D035 | Run the self-hosted compiler with a 512 MiB memory limit and 50,000,000 instructions so the bootstrap is not dominated by collection under memory pressure. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D036 | Make statement semicolons optional: a line break outside `( )` and `[ ]` ends a statement, and an optional continuation must stay on the statement's line. This is a recorded exception to SYNTAX-2. | `docs/authority/SPEC.md`, `docs/authority/SYNTAX.md` |
| D037 | Allow Metal f32 kernels to flush subnormals to zero, as Apple GPUs do even with fast math off, while keeping value-level failures device-independent. | `docs/authority/SPEC.md` |
| D038 | Allow Metal `exp`, `softmax`, sums, means, and matrix products to differ from the CPU by f32 rounding, since Apple GPUs have no f64; element-wise arithmetic, `sqrt`, `max`, and `min` still agree apart from subnormals and the sign of zero. | `docs/authority/SPEC.md` |
| D039 | Add a storage-only `u32` tensor dtype for packed words and `gptq_matmul` for GPTQ 4-bit weights (group 128, zero 8), with a stacked-expert form; integer arithmetic stays out of scope. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D040 | Device tensors retain their authorizing `gpu` capabilities, and every device operation re-checks them, so revocation stops GPU work at the next operation; reads into host values, such as `to_cpu`, stay allowed after revocation. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |
| D041 | Retire `gpu_matmul`, which reached the GPU without a capability: the compiler drops it, and host ID 97 stays reserved but always fails with `LANA_ERR_CAPABILITY`. `to_device` then `matmul` replaces it. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D042 | Add generic `concat`, `rope`, and `attention` built-ins. A KV cache grows by immutable `concat`. Model-specific limits (Qwen's 40,960 positions, the f16 range of cached values, cache capacity) belong to the model harness, not the built-ins. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D043 | Add a generic `topk` built-in with a fixed tie rule (lower position first), and a per-slot input form of `gptq_matmul` for the expert down projection. Qwen's router selects on logits: `softmax` of the 8 selected logits equals transformers' softmax-then-renormalize weights (`norm_topk_prob: true`) and avoids ties that softmax rounding can create. The choice of k = 8 and the routing belong to the model harness. Near-ties can select different experts on CPU and Metal, because the logits differ by matmul rounding (D038). | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D044 | Add `read_tensor` for raw little-endian tensor bytes, so real-size weights load without JSON, and aggregate device totals in `--stats` (dispatches, uploads, upload bytes, reads), so a person can see whether model work stayed on the GPU. These are totals on request, not a per-operation log. Reductions over any axis may run on Metal within the D038 rounding allowance. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D045 | Device tensors hold no CPU copy: `to_device` copies values into device memory and keeps nothing on the CPU, so weights cost their size once. Device allocations stop at the device's recommended working set, failing with `LANA_ERR_OOM` rather than letting the system swap. A full model's depth is measured by reusing one layer's weights with a separate KV cache per layer; the weight budget is the measured per-layer size times the layer count. | `docs/authority/SPEC.md` |
| D046 | Queue device work and submit it together, so a decode step waits on the GPU once instead of after every operation. Capabilities are checked when an operation is requested: revocation stops operations requested after it, and already-requested operations complete. A data error in queued work is reported at the next host read, as the earliest failing operation's error, and no value computed from it reaches the host. Queued work stays charged against the memory limit until it completes. Add `rms_norm` and `silu_mul` so each runs as one kernel, and state that `gptq_matmul`, `rms_norm`, and `attention` rows do not depend on the number of rows, so cached and whole-sequence decoding agree exactly. `--stats` reports `waits`, the times the CPU waited for unfinished device work. | `docs/authority/SPEC.md`, `docs/authority/VM.md`, `docs/authority/BYTECODE.md` |
| D047 | Add an opt-in tensor cache with a hard byte budget and least-recently-used removal (`tensor_cache`, `cache_get`), so a model whose experts do not fit in device memory can stream them from disk; without a cache, D045's refusal stays the default. Removing an entry never invalidates a tensor in use. `gptq_matmul` accepts arrays of per-expert tensors, identical to the stacked form, so cached experts are never copied into one tensor; tensors stay immutable. The cache is generic: which tensors to fetch belongs to the model harness. On macOS, misses bypass the file-system cache. `--stats` reports cache hits, misses, bytes loaded, and evictions. | `docs/authority/SPEC.md`, `docs/authority/VM.md`, `docs/authority/BYTECODE.md` |
| D048 | `cache_get` accepts arrays of dtypes, shapes, and offsets and returns an array of tensors, identical in results, cache state, and totals to single calls in order, so a harness fetches a layer's experts in one call and its misses are read concurrently (one expert's six regions read together: about 2.5 GB/s against 1.5 GB/s one at a time on the reference SSD). Every check runs before any removal; a failed read adds none of the call's misses. | `docs/authority/SPEC.md`, `docs/authority/VM.md`, `docs/authority/BYTECODE.md` |
| D049 | `attention` accepts arrays of key and value blocks, identical to the joined form, so a KV cache grows as a list of fixed blocks and a decode step copies at most one block instead of the whole cache (about 5.6 ms per 1,000 cached tokens on the reference Mac). Tensors stay immutable. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md`, `docs/authority/VM.md` |
| D050 | Lana's model weight format is safetensors. Add `safetensors_index`, which validates a header and returns each tensor's dtype, shape, and file offset for `read_tensor` and `cache_get`, so a model is one file readable by standard tools and Lana validates the untrusted header in one place. The Qwen harness stores each expert's six tensors adjacent and drops the stacked layout. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md`, `docs/authority/VM.md` |
| D051 | On Metal, `attention` with head width 64, 128, or 256 runs on the GPU matrix units: one 32-thread group per (token, KV head, tile of eight query heads), zero-padded past the group's heads, with 256-key slices folded in key order. Prompts and decoding use the same arithmetic, so the row-independence rule holds; Metal rounding changes (the 1,000- and 8,000-token Qwen runs choose the same tokens; logits differ in the last bits). An 8,000-token prompt took 52 s instead of 174 s, and decoding after it 30 ms per token instead of 39, on the reference Mac. Other head widths keep the earlier kernels. | `docs/authority/VM.md` |
| D052 | Add `affine_matmul` for 4-bit affine weights in MLX's layout (u32 `[m, n/8]`, bf16 scales and biases per 64 inputs, `w = scale * q + bias`), with the slots, per-slot, and array forms of `gptq_matmul`, and let `read_tensor` and `cache_get` read bf16. Accelana stores its weights this way; a separate op reads them in place, so streamed experts need no repacking, and `gptq_matmul` stays unchanged. | `docs/authority/SPEC.md`, `docs/authority/BYTECODE.md` |
| D053 | Device views stay on the device. A Metal operation given a view (an indexed row, slice, transpose, offset, or stride) copies it to a contiguous device tensor with one strided-copy kernel, instead of falling back to element-by-element host reads; `gather` and `concat` run on the device for every device dtype (they copy raw words); and `gather` and `concat` accept `u32`. The Accelana embedding lookup decoded each token's row through host reads, about 2,048 per token per earlier token, 445,274 for a 20-token prompt; with these, the lookup is three `gather`s, one `affine_matmul`, and one device copy, with no host reads. A discrete GPU (the CUDA backend) would pay the same fallback as bus transfers. `gather` is specified for the first time. | `docs/authority/SPEC.md`, `docs/authority/VM.md` |

The package-manager proposal formerly numbered 17 was never implemented as
accepted behavior and is intentionally absent. Current hosted packages are
specified directly in `docs/authority/SPEC.md` and `docs/authority/VM.md`.
